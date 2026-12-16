import { Workflow } from "./workflow.js";

const element = id => document.getElementById(id);
const input = element("file");
const photo = element("photo");
const stage = element("stage");
const canvas = element("canvas");
const generate = element("generate");
const download = element("download-scene");
const downloadPly = element("download-ply");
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
let viewer;
let currentScene;
let activeGeneration;
let motionSession;

function announce(text, error = false) {
  if (notice.textContent !== text) notice.textContent = text;
  const panel = element("notice-panel");
  panel.hidden = !text;
  panel.toggleAttribute("data-error", error);
}

function reportProgress(value) {
  document.dispatchEvent(new CustomEvent("sharp:progress", { detail: { value } }));
}

function setMetrics(scene) {
  element("metric-preview").textContent = scene?.splats?.toLocaleString() ?? "—";
  element("metric-predicted").textContent = scene?.predicted?.toLocaleString() ?? "—";
  const inference = scene?.timings?.predict;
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

function updateControls() {
  generate.disabled = !selected.file || !server.ready || Boolean(activeGeneration) || Boolean(selected.result);
  const plyURL = selected.result?.scene.ply_url;
  downloadPly.hidden = !plyURL;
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
  document.dispatchEvent(new CustomEvent("sharp:sources", { detail: {
    selected: selected.id,
    exampleAvailable: Boolean(server.example || server.ready || example.result),
    photos: [...sources.values()].filter(entry => entry.file).map(entry => ({
      id: entry.id, name: entry.name, url: entry.url, pending: Boolean(entry.pending),
      status: entry.result ? "Scene ready" : entry.pending ? "Processing" : entry.error ? "Failed" : "Photo",
    })),
  } }));
}

function presentStatus() {
  reportProgress(selected.pending ? selected.progress : undefined);
  const summary = selected.error ? "Processing stopped."
    : selected.result || selected.pending ? ""
    : selected.file ? "Generate a scene to measure each stage." : "Upload an image to measure each stage.";
  workflow.update(selected.workflow ?? emptyWorkflow, summary);
  announce(selected.exporting ? "Preparing the full PLY scene…" : selected.error || selected.message || (!server.ready ? server.detail : ""), Boolean(selected.error || (!server.ready && server.detail)));
  if (!currentScene) {
    sceneHelp.textContent = selected.result ? "Loading the saved 3D scene…"
      : selected.pending ? "Generating a spatial scene…"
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
  canvas.hidden = !showing;
  stage.toggleAttribute("data-scene", showing);
  if (showing) photo.setAttribute("aria-hidden", "true");
  else photo.removeAttribute("aria-hidden");
  reset.hidden = !showing;
  zoomControls.hidden = !showing;
  motionButton.hidden = !showing || !motionAvailable;
  if (!showing) stopMotion();
  if (currentScene) sceneHelp.textContent = showing ? sceneInstructions() : "Switch to 3D to explore depth";
  document.dispatchEvent(new CustomEvent("sharp:view", {
    detail: { mode: showing ? "scene" : "photo", sceneReady: Boolean(currentScene) },
  }));
  element("view-tag").textContent = showing ? "Live 3D scene" : selected.file ? "Source photo" : "Example photo";
  if (showing) viewer.invalidate();
}

function fitPhoto() {
  if (photo.naturalWidth && photo.naturalHeight) {
    stage.style.setProperty("--photo-aspect", String(photo.naturalWidth / photo.naturalHeight));
  }
}

photo.addEventListener("load", fitPhoto);
if (photo.complete) fitPhoto();

function selectSource(entry, loadExample = true) {
  selected = entry;
  selectionVersion += 1;
  photo.src = entry.url;
  photo.alt = entry.file ? `Source photo ${entry.name}` : "NASA astronaut Eileen Collins";
  element("source-current").textContent = entry.name;
  currentScene = undefined;
  setMetrics(entry.result?.scene);
  mode(false);
  updateControls();
  presentStatus();

  if (entry.result) void showResult(entry);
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
  predicting: "Estimating depth and scene geometry…",
  decoding: "Decoding the Gaussian scene…",
  packing: "Preparing the interactive preview…",
};

async function generateScene(entry) {
  let body = entry.file;
  if (!body) {
    const response = await fetch(sample);
    if (!response.ok) throw new Error("The example photo could not be loaded.");
    body = await response.blob();
  }
  let job = await fetch("/api/jobs", { method: "POST", body }).then(jsonResponse);
  while (job.phase !== "ready" && job.phase !== "error") {
    entry.workflow = job.workflow ?? entry.workflow;
    entry.progress = job.progress;
    entry.message = stages[job.phase] ?? entry.message;
    if (entry === selected) presentStatus();
    await new Promise(resolve => setTimeout(resolve, 650));
    job = await fetch(`/api/jobs/${job.id}`, { cache: "no-store" }).then(jsonResponse);
  }
  entry.workflow = job.workflow ?? emptyWorkflow;
  if (job.phase === "error") throw new Error(job.detail);
  return job.scene;
}

async function run(entry) {
  const builtIn = entry === example && server.example;
  if (entry.pending || entry.result || (!builtIn && (!server.ready || activeGeneration))) return;
  if (!builtIn) activeGeneration = entry;
  entry.pending = true;
  entry.error = "";
  entry.progress = null;
  entry.message = builtIn ? "Loading the example scene…" : "Uploading image…";
  entry.workflow = builtIn ? emptyWorkflow : { current: "upload", seconds: {} };
  updateControls();
  if (entry === selected) presentStatus();

  try {
    const scene = builtIn
      ? await fetch("/assets/example.json", { cache: "no-cache" }).then(jsonResponse)
      : await generateScene(entry);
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
    entry.result = { scene, blob, url: URL.createObjectURL(blob) };
    entry.workflow = { current: null, seconds: {
      ...seconds, preview: (performance.now() - previewStart) / 1000,
    } };
    const name = scene.backend === "rk3588-hybrid" ? "RK3588 hybrid" : scene.backend.toUpperCase();
    entry.message = builtIn ? "Example scene ready." : `Scene ready. ${scene.timings.predict.toFixed(1)} s inference on ${name}.`;
    if (entry === selected) setMetrics(scene);
  } catch (error) {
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

generate.addEventListener("click", () => void run(selected));
document.addEventListener("sharp:source-action", ({ detail }) => {
  const entry = sources.get(detail.id);
  if (!entry) return;
  if (detail.action === "select") selectSource(entry);
  if (detail.action === "remove") removeSource(entry);
});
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
    workflow.configure(server.backend);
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
