import { MaskEditor, clampEdgeParams } from "./mask_editor.js";
import { Workflow } from "./workflow.js";

const element = id => document.getElementById(id);
const input = element("file");
const photo = element("photo");
const stage = element("stage");
const canvas = element("canvas");
const maskCanvas = element("mask-canvas");
const generate = element("generate");
const download = element("download-scene");
const downloadPly = element("download-ply");
const downloadVideo = element("download-video");
const downloadVideoLabel = element("download-video-label");
const photoMode = element("view-photo");
const sceneMode = element("view-scene");
const notice = element("notice");
const expand = element("expand");
const reset = element("reset");
const zoomControls = element("zoom-controls");
const zoomIn = element("zoom-in");
const zoomOut = element("zoom-out");
const zoomReset = element("zoom-reset");
const motionButton = element("phone-motion");
const sceneHelp = element("scene-help");
const preview = stage.closest(".preview-card");
const touchDevice = navigator.maxTouchPoints > 0 || matchMedia("(pointer: coarse)").matches;
const motionAvailable = touchDevice && isSecureContext && "DeviceOrientationEvent" in window;
const sample = "/assets/example.webp";
const workflow = new Workflow(element("workflow-steps"), element("workflow-total"), element("workflow-summary"));
const emptyWorkflow = { current: null, seconds: {} };
workflow.configure("rknn");
workflow.update(emptyWorkflow, "Upload an image to measure each stage.");

let server = {};
const example = { id: "example", name: "Eileen Collins", url: sample };
const sources = new Map([[example.id, example]]);
let selected = example;
let nextSourceId = 0;
let selectionVersion = 0;
let maskEditorEntryId = null;
let viewer;
let maskEditor;
let currentScene;
let activeGeneration;
let motionSession;
let selectedMode = "layered";

function announce(text, error = false) {
  if (notice.textContent !== text) notice.textContent = text;
  const panel = element("notice-panel");
  panel.hidden = !text;
  panel.toggleAttribute("data-error", error);
}

function reportProgress(value) {
  document.dispatchEvent(new CustomEvent("sharp:progress", { detail: { value } }));
}

function predictSeconds(scene) {
  const direct = scene?.timings?.predict;
  if (Number.isFinite(direct)) return direct;
  const t = scene?.timings;
  if (!t) return null;
  const parts = [t.inpaint, t.predict_bg, t.predict_fg];
  if (parts.some(Number.isFinite)) {
    return parts.reduce((sum, v) => sum + (Number.isFinite(v) ? v : 0), 0);
  }
  return null;
}

function setMetrics(scene) {
  element("metric-preview").textContent = scene?.splats?.toLocaleString() ?? "—";
  element("metric-predicted").textContent = scene?.predicted?.toLocaleString() ?? "—";
  const inference = predictSeconds(scene);
  element("metric-inference").textContent = Number.isFinite(inference) ? `${inference.toFixed(1)} s` : "—";
  element("scene-info").textContent = scene
    ? `${scene.width.toLocaleString()} × ${scene.height.toLocaleString()} source image`
    : "Ready when a 3D scene loads.";
}

async function jsonResponse(response) {
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || `The server returned ${response.status}.`);
  return data;
}

function dispatchMode() {
  const rknnOnly = server.backend === "rknn";
  const modeValue = rknnOnly ? "full" : selectedMode;
  const locked = Boolean(activeGeneration) || Boolean(selected.pending) ||
    selected.phase === "awaiting_mask" || Boolean(selected.result);
  document.dispatchEvent(new CustomEvent("sharp:mode", {
    detail: { mode: modeValue, rknnOnly, locked },
  }));
}

function dispatchMaskState() {
  const active = selected.phase === "awaiting_mask" && !selected.pending;
  document.dispatchEvent(new CustomEvent("sharp:mask", {
    detail: {
      active,
      view: maskEditor?.view ?? "overlay",
      tool: maskEditor?.tool ?? "add",
      brushSize: maskEditor?.brushSize ?? 24,
      edgeGrow: selected.edgeGrow ?? 0,
      edgeFeather: selected.edgeFeather ?? 1,
      inpaintBg: selected.inpaintBg ?? true,
      pushBgBehind: selected.pushBgBehind ?? true,
      bgModel: selected.bgModel ?? "moge",
      canUndo: maskEditor?.canUndo() ?? false,
      dirty: maskEditor?.isDirty() ?? false,
      noSubjectDetected: Boolean(selected.maskMeta?.no_subject_detected),
    },
  }));
}

function updateControls() {
  generate.disabled = !selected.file || !server.ready || Boolean(activeGeneration) ||
    Boolean(selected.result) || selected.phase === "awaiting_mask";
  const plyURL = selected.result?.scene.ply_url;
  downloadPly.hidden = !plyURL;
  downloadVideo.hidden = !selected.result;
  download.hidden = !selected.result;
  if (selected.result) {
    download.href = selected.result.url;
    const name = selected.name.replace(/\.[^.]+$/, "") || "scene";
    download.download = `${name}.splat`;
  } else {
    download.removeAttribute("href");
  }
  downloadPly.disabled = Boolean(selected.exporting);
  element("download-ply-label").textContent = selected.exporting ? "Preparing PLY…" : "Download PLY";
  downloadVideo.disabled = Boolean(selected.exportingVideo || selected.repacking);
  downloadVideoLabel.textContent = selected.exportingVideo
    ? `Exporting video… ${Math.round((selected.videoProgress ?? 0) * 100)}%`
    : "Download loop video";
  document.dispatchEvent(new CustomEvent("sharp:sources", { detail: {
    selected: selected.id,
    exampleAvailable: Boolean(server.example || server.ready || example.result),
    photos: [...sources.values()].filter(entry => entry.file).map(entry => ({
      id: entry.id, name: entry.name, url: entry.url, pending: Boolean(entry.pending),
      status: entry.result ? "Scene ready"
        : entry.pending ? "Processing"
        : entry.phase === "awaiting_mask" ? "Mask preview"
        : entry.error ? "Failed"
        : "Photo",
    })),
  } }));
  dispatchMode();
  dispatchMaskState();
  dispatchSceneBgState();
}

function dispatchSceneBgState() {
  const scene = selected.result?.scene;
  const available = Boolean(scene?.bg_depth_url);
  document.dispatchEvent(new CustomEvent("sharp:scene-bg", {
    detail: {
      available,
      pushBgBehind: scene?.push_bg_behind ?? true,
      busy: Boolean(selected.repacking || selected.exportingVideo),
    },
  }));
}

function presentStatus() {
  reportProgress(selected.pending ? selected.progress : undefined);
  const summary = selected.error ? "Processing stopped."
    : selected.result || selected.pending ? ""
    : selected.phase === "awaiting_mask" ? "Review the subject mask, then click Reconstruct 3D."
    : selected.file ? "Generate a scene to measure each stage." : "Upload an image to measure each stage.";
  workflow.update(selected.workflow ?? emptyWorkflow, summary);
  announce(selected.exporting ? "Preparing the full PLY scene…" : selected.error || selected.message || (!server.ready ? server.detail : ""), Boolean(selected.error || (!server.ready && server.detail)));
  if (!currentScene) {
    sceneHelp.textContent = selected.result ? "Loading the saved 3D scene…"
      : selected.pending ? "Generating a spatial scene…"
      : selected.phase === "awaiting_mask" ? "Paint to refine the subject mask, then click Reconstruct 3D."
      : selected.file ? (activeGeneration ? "Another photo is being processed." : "Ready to generate.")
      : "Choose the built-in example or upload photos.";
  }
}

function sceneInstructions() {
  if (!touchDevice) return "Drag for depth · scroll to zoom · Shift+drag to pan";
  if (!isSecureContext) return "Drag for depth · pinch to zoom · phone motion needs HTTPS";
  return motionAvailable ? "Drag or enable phone motion · pinch to zoom" : "Drag for depth · pinch to zoom";
}

function updateZoomControls({ zoom, minZoom, maxZoom }) {
  zoomReset.textContent = `${Math.round(zoom * 100)}%`;
  zoomOut.disabled = zoom <= minZoom + 0.001;
  zoomIn.disabled = zoom >= maxZoom - 0.001;
}

function stopMotion() {
  motionSession?.abort();
  motionSession = undefined;
  motionButton.disabled = false;
  motionButton.setAttribute("aria-pressed", "false");
  if (viewer) viewer.motionReference = null;
}

async function toggleMotion() {
  if (motionSession) {
    stopMotion();
    sceneHelp.textContent = sceneInstructions();
    return;
  }
  if (!motionAvailable || !currentScene || canvas.hidden) return;

  const session = new AbortController();
  motionSession = session;
  motionButton.disabled = true;
  try {
    if (typeof DeviceOrientationEvent.requestPermission === "function" &&
        await DeviceOrientationEvent.requestPermission() !== "granted") {
      throw new Error("Phone motion was denied. Drag the scene to see the depth effect.");
    }
    if (session.signal.aborted) return;
    motionButton.disabled = false;
    motionButton.setAttribute("aria-pressed", "true");
    sceneHelp.textContent = "Tilt your phone to shift the background.";

    const timeout = setTimeout(() => {
      stopMotion();
      sceneHelp.textContent = "No motion data available. Drag the scene to see the depth effect.";
    }, 3200);
    session.signal.addEventListener("abort", () => clearTimeout(timeout), { once: true });
    window.addEventListener("deviceorientation", event => {
      if (!Number.isFinite(event.beta) || !Number.isFinite(event.gamma)) return;
      clearTimeout(timeout);
      viewer.applyDeviceTilt(event.beta, event.gamma, screen.orientation?.angle ?? window.orientation ?? 0);
    }, { signal: session.signal });
  } catch (error) {
    if (session.signal.aborted) return;
    stopMotion();
    sceneHelp.textContent = error.message || "Phone motion is unavailable. Drag the scene to see the depth effect.";
  }
}

function mode(scene) {
  const showing = Boolean(scene && currentScene);
  const masking = selected.phase === "awaiting_mask" && !selected.pending && !showing;
  photo.hidden = showing;
  canvas.hidden = !showing;
  stage.toggleAttribute("data-scene", showing);
  if (showing || masking) photo.setAttribute("aria-hidden", "true");
  else photo.removeAttribute("aria-hidden");
  reset.hidden = !showing;
  zoomControls.hidden = !showing;
  motionButton.hidden = !showing || !motionAvailable;
  if (!showing) stopMotion();
  if (currentScene) sceneHelp.textContent = showing ? sceneInstructions() : "Switch to 3D to explore depth";
  document.dispatchEvent(new CustomEvent("sharp:view", {
    detail: { mode: showing ? "scene" : "photo", sceneReady: Boolean(currentScene) },
  }));
  element("view-tag").textContent = showing ? "Live 3D scene"
    : masking ? "Mask preview"
    : selected.file ? "Source photo" : "Example photo";
  if (showing) viewer.invalidate();
}

function fitPhoto() {
  if (photo.naturalWidth && photo.naturalHeight) {
    stage.style.setProperty("--photo-aspect", String(photo.naturalWidth / photo.naturalHeight));
  }
}

photo.addEventListener("load", fitPhoto);
if (photo.complete) fitPhoto();

function loadImageElement(url) {
  return new Promise((resolve, reject) => {
    const img = new window.Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("The mask image could not be loaded."));
    img.src = url;
  });
}

function ensureMaskEditor() {
  if (!maskEditor) {
    maskEditor = new MaskEditor(maskCanvas, {
      onChange: () => dispatchMaskState(),
    });
  }
  return maskEditor;
}

async function loadMaskForEntry(entry) {
  const version = selectionVersion;
  maskEditorEntryId = null;
  const editor = ensureMaskEditor();
  try {
    if (entry.maskState) {
      editor.restoreState(entry.maskState);
    } else {
      const [photoImg, maskImg] = await Promise.all([
        loadImageElement(entry.url),
        loadImageElement(entry.maskUrl),
      ]);
      if (version !== selectionVersion || selected !== entry) return;
      editor.load(photoImg, maskImg);
    }
    if (version !== selectionVersion || selected !== entry) return;
    maskEditorEntryId = entry.id;
    editor.setEdgeParams(entry.edgeGrow ?? 0, entry.edgeFeather ?? 1);
    mode(false);
    dispatchMaskState();
  } catch (error) {
    maskEditorEntryId = null;
    if (version === selectionVersion && selected === entry) {
      announce(error.message, true);
    }
  }
}

function selectSource(entry, loadExample = true) {
  if (
    selected &&
    selected !== entry &&
    selected.phase === "awaiting_mask" &&
    maskEditor &&
    maskEditorEntryId === selected.id
  ) {
    selected.maskState = maskEditor.exportState();
  }
  maskEditorEntryId = null;
  selected = entry;
  selectionVersion += 1;
  photo.src = entry.url;
  photo.alt = entry.file ? `Source photo ${entry.name}` : "NASA astronaut Eileen Collins";
  element("source-current").textContent = entry.name;
  currentScene = undefined;
  setMetrics(entry.result?.scene);
  const activeMode = entry.mode ?? (entry === example ? "full" : selectedMode);
  workflow.configure(server.backend, activeMode);
  mode(false);
  updateControls();
  presentStatus();

  if (entry.result) void showResult(entry);
  else if (entry.phase === "awaiting_mask") void loadMaskForEntry(entry);
  else if (entry === example && loadExample) void run(entry);
}

function choose(files) {
  let first;
  let skipped = 0;
  for (const file of files) {
    if (!file.size || file.size > (server.max_bytes || 20 * 1024 * 1024) ||
        (file.type && !["image/jpeg", "image/png", "image/webp"].includes(file.type))) {
      skipped += 1;
      continue;
    }
    const id = String(++nextSourceId);
    const entry = { id, file, name: file.name, url: URL.createObjectURL(file) };
    sources.set(id, entry);
    first ??= entry;
  }
  if (first) selectSource(first);
  if (skipped) announce(`Skipped ${skipped} ${skipped === 1 ? "file" : "files"}. Choose JPEG, PNG or WebP up to 20 MB each.`, true);
}

function removeSource(entry) {
  if (!entry.file || entry.pending) return;
  if (entry.jobId && entry.phase === "awaiting_mask") {
    fetch(`/api/jobs/${entry.jobId}`, { method: "DELETE" }).catch(() => {});
  }
  sources.delete(entry.id);
  URL.revokeObjectURL(entry.url);
  if (entry.result) URL.revokeObjectURL(entry.result.url);
  if (entry === selected) {
    selectSource([...sources.values()].at(-1), false);
  } else {
    updateControls();
  }
}

async function showResult(entry) {
  const version = selectionVersion;
  const { scene, blob } = entry.result;
  try {
    const [data, renderer] = await Promise.all([blob.arrayBuffer(), viewer ? null : import("./viewer.js")]);
    if (version !== selectionVersion) return;
    if (!viewer) {
      viewer = new renderer.SplatViewer(canvas, message => {
        currentScene = undefined;
        mode(false);
        announce(message, true);
        sceneHelp.textContent = "The saved scene is available to download.";
      }, updateZoomControls);
    }
    viewer.setScene(scene, data);
    currentScene = scene;
    mode(true);
  } catch (error) {
    if (version === selectionVersion) {
      announce(error.message, true);
      sceneHelp.textContent = "The saved scene is available to download.";
    }
  }
}

const stages = {
  queued: "Waiting for the processor…",
  loading: "Loading SHARP for the first run…",
  segmenting: "Segmenting subject…",
  inpainting: "Inpainting background…",
  predicting: "Estimating depth and scene geometry…",
  predicting_bg: "Reconstructing background 3D…",
  predicting_fg: "Reconstructing foreground 3D…",
  merging: "Merging foreground and background…",
  decoding: "Decoding the Gaussian scene…",
  packing: "Preparing the interactive preview…",
};

async function pollJob(entry, initialJob) {
  let job = initialJob;
  while (job.phase !== "ready" && job.phase !== "error" && job.phase !== "awaiting_mask") {
    entry.workflow = job.workflow ?? entry.workflow;
    entry.progress = job.progress;
    entry.message = stages[job.phase] ?? entry.message;
    if (entry === selected) presentStatus();
    await new Promise(resolve => setTimeout(resolve, 650));
    job = await fetch(`/api/jobs/${job.id}`, { cache: "no-store" }).then(jsonResponse);
  }
  entry.workflow = job.workflow ?? emptyWorkflow;
  if (job.phase === "error") throw new Error(job.detail);
  return job;
}

async function finalizeScene(entry, scene, builtIn) {
  const seconds = (builtIn ? scene.workflow : entry.workflow)?.seconds ?? {};
  entry.progress = builtIn ? null : 94;
  entry.message = "Loading the 3D scene…";
  entry.workflow = { current: "preview", seconds };
  if (entry === selected) presentStatus();
  const previewStart = performance.now();
  const response = await fetch(scene.url);
  if (!response.ok) throw new Error("The scene file could not be loaded.");
  const blob = await response.blob();
  if (!Number.isSafeInteger(scene.splats) || scene.splats <= 0 || blob.size !== scene.splats * 32) {
    throw new Error("The scene data is incomplete.");
  }
  entry.phase = "ready";
  entry.result = { scene, blob, url: URL.createObjectURL(blob) };
  entry.workflow = { current: null, seconds: {
    ...seconds, preview: (performance.now() - previewStart) / 1000,
  } };
  const name = scene.backend === "rk3588-hybrid" ? "RK3588 hybrid" : scene.backend.toUpperCase();
  const inference = predictSeconds(scene);
  const timeText = Number.isFinite(inference) ? `${inference.toFixed(1)} s inference on ${name}` : `Ready on ${name}`;
  entry.message = builtIn ? "Example scene ready." : `Scene ready. ${timeText}.`;
  if (entry === selected) setMetrics(scene);
}

async function run(entry) {
  const builtIn = entry === example && server.example;
  if (entry.pending || entry.result || entry.phase === "awaiting_mask" || (!builtIn && (!server.ready || activeGeneration))) return;
  const runMode = builtIn || server.backend === "rknn" ? "full" : selectedMode;
  if (!builtIn) activeGeneration = entry;
  entry.mode = runMode;
  entry.pending = true;
  entry.phase = "uploading";
  entry.error = "";
  entry.progress = null;
  entry.message = builtIn ? "Loading the example scene…" : "Uploading image…";
  entry.workflow = builtIn ? emptyWorkflow : { current: "upload", seconds: {} };
  if (!builtIn) workflow.configure(server.backend, runMode);
  updateControls();
  if (entry === selected) presentStatus();

  try {
    if (builtIn) {
      const scene = await fetch("/assets/example.json", { cache: "no-cache" }).then(jsonResponse);
      await finalizeScene(entry, scene, true);
    } else {
      const initialJob = await fetch(`/api/jobs?mode=${encodeURIComponent(runMode)}`, {
        method: "POST",
        body: entry.file,
      }).then(jsonResponse);
      entry.jobId = initialJob.id;
      const job = await pollJob(entry, initialJob);
      if (job.phase === "awaiting_mask") {
        entry.phase = "awaiting_mask";
        entry.maskUrl = job.mask_url;
        entry.maskMeta = job.mask_meta ?? {};
        entry.edgeGrow = 0;
        entry.edgeFeather = 1;
        entry.inpaintBg = true;
        entry.pushBgBehind = true;
        entry.bgModel = "moge";
        entry.maskState = undefined;
        entry.progress = undefined;
        entry.message = "Review the subject mask, then click Reconstruct 3D.";
        if (entry === selected) void loadMaskForEntry(entry);
        return;
      }
      await finalizeScene(entry, job.scene, false);
    }
  } catch (error) {
    entry.phase = "error";
    entry.workflow = { ...entry.workflow, current: null };
    entry.error = error.message;
  } finally {
    entry.pending = false;
    if (activeGeneration === entry) activeGeneration = undefined;
    updateControls();
    if (entry === selected || !selected.pending) presentStatus();
    if (entry === selected && entry.result) void showResult(entry);
  }
}

async function reconstructEntry(entry, targetMode) {
  if (!entry?.jobId || entry.phase !== "awaiting_mask" || entry.pending || activeGeneration) return;
  if (selected === entry && maskEditor) {
    entry.maskState = maskEditor.exportState();
  }
  activeGeneration = entry;
  entry.mode = targetMode;
  entry.pending = true;
  entry.phase = "queued";
  entry.error = "";
  entry.progress = 12;
  entry.message = "Starting 3D reconstruction…";
  workflow.configure(server.backend, targetMode);
  updateControls();
  if (entry === selected) {
    mode(false);
    presentStatus();
  }

  try {
    let response;
    if (targetMode === "full") {
      response = await fetch(`/api/jobs/${entry.jobId}/reconstruct`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: "full" }),
      });
    } else if (maskEditor && maskEditor.isDirty()) {
      const maskBlob = await maskEditor.exportMaskBlob();
      const form = new FormData();
      form.append("mode", "layered");
      form.append("edge_grow", String(entry.edgeGrow ?? 0));
      form.append("edge_feather", String(entry.edgeFeather ?? 1));
      form.append("inpaint_bg", String(entry.inpaintBg ?? true));
      form.append("push_bg_behind", String(entry.pushBgBehind ?? true));
      form.append("bg_model", entry.bgModel ?? "moge");
      form.append("mask", maskBlob, "mask.png");
      response = await fetch(`/api/jobs/${entry.jobId}/reconstruct`, {
        method: "POST",
        body: form,
      });
    } else {
      response = await fetch(`/api/jobs/${entry.jobId}/reconstruct`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          mode: "layered",
          edge_grow: entry.edgeGrow ?? 0,
          edge_feather: entry.edgeFeather ?? 1,
          inpaint_bg: entry.inpaintBg ?? true,
          push_bg_behind: entry.pushBgBehind ?? true,
          bg_model: entry.bgModel ?? "moge",
        }),
      });
    }
    const initialJob = await jsonResponse(response);
    const job = await pollJob(entry, initialJob);
    await finalizeScene(entry, job.scene, false);
  } catch (error) {
    entry.phase = "error";
    entry.workflow = { ...entry.workflow, current: null };
    entry.error = error.message;
  } finally {
    entry.pending = false;
    if (activeGeneration === entry) activeGeneration = undefined;
    updateControls();
    if (entry === selected || !selected.pending) presentStatus();
    if (entry === selected && entry.result) void showResult(entry);
  }
}

input.addEventListener("change", () => {
  choose(input.files);
  input.value = "";
});
const drop = element("drop");
drop.addEventListener("dragover", event => {
  event.preventDefault();
  drop.setAttribute("data-drag", "");
});
drop.addEventListener("dragleave", event => {
  if (!drop.contains(event.relatedTarget)) drop.removeAttribute("data-drag");
});
drop.addEventListener("drop", event => {
  event.preventDefault();
  drop.removeAttribute("data-drag");
  choose(event.dataTransfer.files);
});

downloadPly.addEventListener("click", async () => {
  const entry = selected;
  const scene = entry.result?.scene;
  if (!scene?.ply_url || entry.exporting) return;
  let url = scene.ply_url;
  entry.exporting = true;
  updateControls();
  announce("Preparing the full PLY scene…");
  let error;
  try {
    if (scene.prepare_ply_url) {
      const response = await fetch(scene.prepare_ply_url, { method: "POST" }).then(jsonResponse);
      url = response.url;
    }
    const link = document.createElement("a");
    link.href = url;
    link.download = `${entry.name.replace(/\.[^.]+$/, "") || "scene"}.ply`;
    document.body.append(link);
    link.click();
    link.remove();
  } catch (failure) {
    error = failure;
  } finally {
    entry.exporting = false;
    updateControls();
    if (entry === selected) announce(error?.message ?? "PLY download started.", Boolean(error));
  }
});

downloadVideo.addEventListener("click", async () => {
  const entry = selected;
  if (!entry?.result || entry.exportingVideo || entry.repacking) return;
  if (canvas.hidden) mode(true);
  if (!viewer?.scene) return;
  entry.exportingVideo = true;
  entry.videoProgress = 0;
  updateControls();
  announce("Recording looping 3D video…");
  let error;
  try {
    const { recordLoopVideo } = await import("./video_export.js");
    const { blob, ext } = await recordLoopVideo(viewer, {
      onProgress: progress => {
        entry.videoProgress = progress;
        if (entry === selected) {
          downloadVideoLabel.textContent = `Exporting video… ${Math.round(progress * 100)}%`;
        }
      },
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${entry.name.replace(/\.[^.]+$/, "") || "scene"}-loop.${ext}`;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (failure) {
    error = failure;
  } finally {
    entry.exportingVideo = false;
    entry.videoProgress = 0;
    updateControls();
    if (entry === selected) announce(error?.message ?? "Looping video download started.", Boolean(error));
  }
});

generate.addEventListener("click", () => void run(selected));
document.addEventListener("sharp:source-action", ({ detail }) => {
  const entry = sources.get(detail.id);
  if (!entry) return;
  if (detail.action === "select") selectSource(entry);
  if (detail.action === "remove") removeSource(entry);
});
document.addEventListener("sharp:mode-select", ({ detail }) => {
  if (server.backend === "rknn") return;
  selectedMode = detail.mode === "full" ? "full" : "layered";
  if (!selected.result && !selected.pending && selected.phase !== "awaiting_mask") {
    workflow.configure(server.backend, selectedMode);
  }
  dispatchMode();
});
document.addEventListener("sharp:mask-action", ({ detail }) => {
  if (selected.phase !== "awaiting_mask") return;
  const { action, value } = detail;
  if (action === "view") {
    maskEditor?.setView(value);
    dispatchMaskState();
  } else if (action === "tool") {
    maskEditor?.setTool(value);
    dispatchMaskState();
  } else if (action === "brushSize") {
    maskEditor?.setBrushSize(value);
    dispatchMaskState();
  } else if (action === "edgeGrow") {
    const clamped = clampEdgeParams(value, selected.edgeFeather ?? 1);
    selected.edgeGrow = clamped.grow;
    maskEditor?.setEdgeParams(selected.edgeGrow, selected.edgeFeather ?? 1);
    dispatchMaskState();
  } else if (action === "edgeFeather") {
    const clamped = clampEdgeParams(selected.edgeGrow ?? 0, value);
    selected.edgeFeather = clamped.feather;
    maskEditor?.setEdgeParams(selected.edgeGrow ?? 0, selected.edgeFeather);
    dispatchMaskState();
  } else if (action === "inpaintBg") {
    selected.inpaintBg = Boolean(value);
    dispatchMaskState();
  } else if (action === "pushBgBehind") {
    selected.pushBgBehind = Boolean(value);
    dispatchMaskState();
  } else if (action === "bgModel") {
    selected.bgModel = value === "sharp" ? "sharp" : "moge";
    dispatchMaskState();
  } else if (action === "undo") {
    maskEditor?.undo();
  } else if (action === "reset") {
    selected.edgeGrow = 0;
    selected.edgeFeather = 1;
    maskEditor?.setEdgeParams(0, 1);
    maskEditor?.reset();
  } else if (action === "switchFull") {
    void reconstructEntry(selected, "full");
  } else if (action === "reconstruct") {
    void reconstructEntry(selected, "layered");
  }
});
document.addEventListener("sharp:scene-bg-toggle", ({ detail }) => {
  void toggleSceneBgDepth(selected, Boolean(detail.pushBgBehind));
});
async function toggleSceneBgDepth(entry, pushBgBehind) {
  const scene = entry?.result?.scene;
  if (!scene?.bg_depth_url || entry.repacking || scene.push_bg_behind === pushBgBehind) return;
  entry.repacking = true;
  dispatchSceneBgState();
  announce(pushBgBehind ? "Moving background behind subject…" : "Restoring original background depth…");
  try {
    const response = await fetch(scene.bg_depth_url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ push_bg_behind: pushBgBehind }),
    }).then(jsonResponse);
    const updatedScene = response.scene;
    const splatResponse = await fetch(updatedScene.url);
    if (!splatResponse.ok) throw new Error("The repacked scene could not be loaded.");
    const blob = await splatResponse.blob();
    if (!Number.isSafeInteger(updatedScene.splats) || updatedScene.splats <= 0 || blob.size !== updatedScene.splats * 32) {
      throw new Error("The repacked scene data is incomplete.");
    }
    if (entry.result?.url) URL.revokeObjectURL(entry.result.url);
    entry.result = { scene: updatedScene, blob, url: URL.createObjectURL(blob) };
    if (entry === selected) {
      setMetrics(updatedScene);
      updateControls();
      await showResult(entry);
      announce(pushBgBehind ? "Background moved behind subject." : "Original background depth restored.");
    }
  } catch (error) {
    if (entry === selected) announce(error.message, true);
  } finally {
    entry.repacking = false;
    dispatchSceneBgState();
  }
}

photoMode.addEventListener("click", () => mode(false));
sceneMode.addEventListener("click", () => mode(true));
reset.addEventListener("click", () => viewer?.reset());
zoomIn.addEventListener("click", () => viewer?.magnify(1.25));
zoomOut.addEventListener("click", () => viewer?.magnify(1 / 1.25));
zoomReset.addEventListener("click", () => viewer?.resetZoom());
motionButton.addEventListener("click", toggleMotion);
if (document.fullscreenEnabled && preview.requestFullscreen) {
  expand.hidden = false;
  expand.addEventListener("click", async () => {
    try {
      if (document.fullscreenElement) await document.exitFullscreen();
      else await preview.requestFullscreen();
    } catch {
      sceneHelp.textContent = "This browser could not expand the preview.";
    }
  });
  document.addEventListener("fullscreenchange", () => {
    const description = document.fullscreenElement === preview ? "Exit full screen" : "Expand preview";
    expand.title = description;
    expand.setAttribute("aria-label", description);
  });
}

async function checkProcessor() {
  try {
    server = await fetch("/api/status", { cache: "no-store" }).then(jsonResponse);
    if (server.backend === "rknn") selectedMode = "full";
    workflow.configure(server.backend, selectedMode);
    if (server.ready) {
      if (server.backend === "rknn") {
        element("processor-rknn").hidden = false;
        element("processor-detail").textContent = server.npu_core === "parallel"
          ? "Three NPU cores process photo tiles in parallel."
          : "RKNN estimates depth on the NPU.";
      } else {
        const deviceLabel = server.device ? server.device.toUpperCase() : "";
        element("processor-detail").textContent = deviceLabel
          ? `Scene generation uses PyTorch on ${deviceLabel}.`
          : "Scene generation uses PyTorch.";
      }
      element("runtime").dataset.ready = "true";
      element("runtime-text").textContent = server.backend === "rknn"
        ? "RK3588 hybrid"
        : (server.device ? `PyTorch (${server.device.toUpperCase()})` : "PyTorch processor");
    } else {
      element("processor-detail").textContent = "Processor unavailable.";
      element("runtime-text").textContent = "Processor unavailable";
      announce(server.detail, true);
    }
  } catch (error) {
    element("processor-detail").textContent = "Processor unavailable.";
    element("runtime-text").textContent = "Processor unavailable";
    announce(error.message, true);
  }
  updateControls();
  presentStatus();
}

checkProcessor();
