import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  MaskEditor,
  clampDefocusStrength,
  clampEdgeParams,
  unionMasks,
} from "../../../web/mask_editor.js";
import { stageNamesForMode } from "../../../web/workflow.js";
import {
  DEFAULT_CAMERA_MOTION,
  normalizeCameraMotion,
  resolveMotionTimeline,
} from "@/engines/cameraPath";
import {
  parseStandaloneHybridParam,
  resolveHybridSceneUrl,
} from "@/engines/hybridHelpers";
import { exportHybridVideo } from "@/engines/hybridVideoExport";
import {
  createGenerationJob,
  deleteJob,
  exportFocusImageJson,
  exportFocusImageMultipart,
  exportSceneToBlender,
  fetchAutosaveFolder,
  fetchAutosaves,
  fetchExampleManifest,
  fetchJob,
  fetchMaskBlob,
  fetchSceneEffects,
  fetchStatus,
  getBlenderBlendUrl,
  getBlenderGlbUrl,
  getBlenderScriptUrl,
  importSplatFile,
  patchPropsVisibility,
  predictSamPoints,
  predictSamText,
  preparePlyExport,
  reconstructJobJson,
  reconstructJobMultipart,
  refineMaskBiRefNetJson,
  refineMaskBiRefNetMultipart,
  removeSceneProps,
  saveSceneEffects,
  triggerAiWaterFlow,
  triggerAutoLights,
  triggerAutoWater,
  triggerCutoutInpaintProps,
  triggerExtractProps,
  triggerRestoreStreet,
  uploadAutosaveFolder,
  uploadFlowMapPng,
} from "@/lib/api";
import {
  applyAccent,
  applyTheme,
  getInitialAccent,
  getInitialTheme,
} from "@/lib/theme";

const SAMPLE_URL = "/assets/example.webp";
const EMPTY_WORKFLOW = { current: null, seconds: {} };
const AUTOSAVE_ALLOWED_TOP =
  /^(metadata\.json|mask\.png|scene\.splat|scene\.spv1|scene\.ply|source\.(jpg|jpeg|png|webp|img))$/i;
const AUTOSAVE_ALLOWED_HYBRID =
  /^hybrid\/.+\.(json|ply|glb|gltf|png|jpg|jpeg|webp|bin)$/i;

const STAGE_LABELS = {
  upload: "Upload photo",
  queue: "Wait for processor",
  segment: "Segment subject",
  inpaint: "Inpaint background",
  predict_bg: "Background 3D",
  predict_fg: "Foreground 3D",
  merge: "Merge layers",
  objects: "Reconstruct objects",
  geometry: "MoGe-3 geometry",
  warm_fit: "3DGS warm fit",
  refine: "Tiled Difix & SH refine",
  pack: "Pack preview",
  preview: "Load 3D preview",
};

const PHASE_MESSAGES = {
  queued: "Waiting for the processor…",
  preparing: "Preparing image…",
  segmenting: "Segmenting subject…",
  inpainting: "Inpainting background…",
  predicting: "Estimating MoGe-3 depth and 3D geometry…",
  reconstructing: "Reconstructing objects with SAM 3D…",
  optimizing: "Running 3DGS warm fit…",
  refining: "Running tiled Difix & full-SH refinement…",
  predicting_bg: "Reconstructing background 3D…",
  predicting_fg: "Reconstructing foreground 3D…",
  merging: "Merging foreground and background…",
  packing: "Preparing the interactive preview…",
};

function readBoolPref(key, fallback) {
  try {
    const val = localStorage.getItem(key);
    if (val === "1" || val === "true") return true;
    if (val === "0" || val === "false") return false;
  } catch {
    // Ignore storage failures.
  }
  return fallback;
}

function writeBoolPref(key, value) {
  try {
    localStorage.setItem(key, value ? "1" : "0");
  } catch {
    // Ignore storage failures.
  }
}

function isSplatFile(file) {
  return /\.(ply|splat|spv1)$/i.test(file?.name || "");
}

function loadImageElement(url) {
  return new Promise((resolve, reject) => {
    const img = new window.Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("The mask image could not be loaded."));
    img.src = url;
  });
}

async function decodeMaskBlobToAlpha(blob, width, height) {
  const url = URL.createObjectURL(blob);
  try {
    const img = await loadImageElement(url);
    const off = document.createElement("canvas");
    off.width = width;
    off.height = height;
    const ctx = off.getContext("2d");
    ctx.drawImage(img, 0, 0, width, height);
    const data = ctx.getImageData(0, 0, width, height).data;
    const alpha = new Uint8ClampedArray(width * height);
    for (let i = 0; i < alpha.length; i += 1) {
      alpha[i] = data[i * 4];
    }
    return alpha;
  } finally {
    URL.revokeObjectURL(url);
  }
}

export function predictInferenceSeconds(scene) {
  const direct = scene?.timings?.predict;
  if (Number.isFinite(direct)) return direct;
  const t = scene?.timings;
  if (!t) return null;
  const parts = [
    t.objects,
    t.geometry,
    t.warm_fit,
    t.refine,
    t.inpaint,
    t.predict_bg,
    t.predict_fg,
  ];
  if (parts.some(Number.isFinite)) {
    return parts.reduce((sum, v) => sum + (Number.isFinite(v) ? v : 0), 0);
  }
  return null;
}

export function sourceEntryStatus(entry) {
  if (!entry) return "";
  if (entry.kind === "standalone-hybrid") return "Hybrid bundle";
  const isAutosave = entry.kind === "autosave" || entry.kind === "autosave-import";
  if (entry.result) {
    if (entry.kind === "splat") return "Imported splat";
    if (isAutosave) {
      return entry.result.scene.has_hybrid ? "Saved · Hybrid 3D" : "Saved scene";
    }
    return "Scene ready";
  }
  if (entry.pending) {
    if (entry.kind === "splat") return "Importing";
    if (isAutosave) return "Loading";
    return "Processing";
  }
  if (entry.phase === "awaiting_mask") return "Mask preview";
  if (entry.error) return "Failed";
  return entry.id === "example" ? "Built-in example" : "Photo";
}

function cloneSourceSummary(entry) {
  return {
    id: entry.id,
    name: entry.name,
    url: entry.url,
    kind: entry.kind,
    mode: entry.mode,
    phase: entry.phase,
    pending: Boolean(entry.pending),
    progress: entry.progress,
    error: entry.error || "",
    message: entry.message || "",
    status: sourceEntryStatus(entry),
    cameraMode: entry.cameraMode || "framed",
    hasScene: Boolean(entry.result),
    hasHybrid: Boolean(resolveHybridSceneUrl(entry.result?.scene) || entry.standaloneHybridUrl),
    hybridSceneUrl:
      entry.standaloneHybridUrl || resolveHybridSceneUrl(entry.result?.scene) || null,
    scene: entry.result?.scene ?? null,
    downloadUrl: entry.result?.url ?? null,
    plyUrl: entry.result?.scene?.ply_url ?? null,
    exporting: Boolean(entry.exporting),
    exportingVideo: Boolean(entry.exportingVideo),
    videoProgress: entry.videoProgress ?? 0,
    workflow: entry.workflow ?? EMPTY_WORKFLOW,
    edgeGrow: entry.edgeGrow ?? 0,
    edgeFeather: entry.edgeFeather ?? 1,
    inpaintBg: entry.inpaintBg ?? true,
    defocusStrength: entry.defocusStrength ?? 0.5,
    exportingFocus: Boolean(entry.exportingFocus),
    noSubjectDetected: Boolean(entry.maskMeta?.no_subject_detected),
    isExample: entry.id === "example",
    removable: entry.id !== "example" && entry.kind !== "standalone-hybrid" && !entry.pending,
    canGenerate:
      (Boolean(entry.file) && entry.kind === "photo") ||
      (entry.id === "example" && !entry.hasScene),
  };
}

export function useStudioStore() {
  const standaloneHybridUrl = useMemo(
    () => parseStandaloneHybridParam(window.location.search),
    [],
  );
  const isStandaloneHybrid = Boolean(standaloneHybridUrl);

  // Appearance & layout preferences
  const [dark, setDark] = useState(getInitialTheme);
  const [accent, setAccent] = useState(getInitialAccent);
  const [leftDockOpen, setLeftDockOpen] = useState(() =>
    isStandaloneHybrid ? false : readBoolPref("splat-left-dock", true),
  );
  const [rightInspectorOpen, setRightInspectorOpen] = useState(() =>
    readBoolPref("splat-right-inspector", true),
  );
  const [zenMode, setZenMode] = useState(false);
  const [telemetryExpanded, setTelemetryExpanded] = useState(false);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  const [compareOpacity, setCompareOpacity] = useState(0);

  // Runtime & autosaves
  const [server, setServer] = useState({
    checked: false,
    ready: false,
    standalone: isStandaloneHybrid,
    device: "",
    detail: null,
    example: false,
    max_bytes: 20 * 1024 * 1024,
    max_import_bytes: 1_500_000_000,
    gs_refine_available: false,
    gs_refine_detail: null,
    sam3d_available: false,
    sam3d_detail: null,
    sam3_available: false,
    sam3_detail: null,
    blender_available: false,
    blender_path: null,
    blender_detail: null,
  });
  const [autosaves, setAutosaves] = useState({
    enabled: false,
    loading: false,
    items: [],
  });

  // Reconstruction configuration
  const [selectedMode, setSelectedMode] = useState("layered");
  const [fullQuality, setFullQuality] = useState("high");
  const [fullAutoObjects, setFullAutoObjects] = useState(false);
  const [fullExportMeshes, setFullExportMeshes] = useState(false);
  const [fullObjectPreset, setFullObjectPreset] = useState("vehicles");

  // Sources registry
  const sourcesRef = useRef(
    new Map([
      ...(isStandaloneHybrid
        ? [
            [
              "standalone",
              {
                id: "standalone",
                name: "Hybrid Bundle",
                url: null,
                kind: "standalone-hybrid",
                standaloneHybridUrl,
                mode: "full",
                phase: "ready",
                workflow: EMPTY_WORKFLOW,
              },
            ],
          ]
        : []),
      [
        "example",
        {
          id: "example",
          name: "Eileen Collins",
          url: SAMPLE_URL,
          kind: "example",
          mode: "full",
          phase: "idle",
          workflow: EMPTY_WORKFLOW,
        },
      ],
    ]),
  );
  const selectedIdRef = useRef(isStandaloneHybrid ? "standalone" : "example");
  const nextIdRef = useRef(0);
  const selectionVersionRef = useRef(0);
  const activeGenIdRef = useRef(null);
  const serverRef = useRef(server);
  serverRef.current = server;

  const [sourceList, setSourceList] = useState(() =>
    [...sourcesRef.current.values()].map(cloneSourceSummary),
  );
  const [selectedId, setSelectedId] = useState(selectedIdRef.current);
  const [viewTab, setViewTab] = useState(isStandaloneHybrid ? "hybrid" : "photo");
  const [notice, setNotice] = useState({ text: "", error: false });
  const [zoomState, setZoomState] = useState({ zoom: 1, minZoom: 0.5, maxZoom: 4 });
  const [motionActive, setMotionActive] = useState(false);
  const [photoAspect, setPhotoAspect] = useState(1);

  // Mask editor state snapshot
  const [maskUi, setMaskUi] = useState({
    view: "overlay",
    tool: "add",
    brushSize: 24,
    canUndo: false,
    dirty: false,
    interactionMode: "brush",
    samClickLabel: 1,
    samPointCount: 0,
    hasSamPreview: false,
  });
  const [samBusy, setSamBusy] = useState(false);
  const [birefBusy, setBirefBusy] = useState(false);
  const [samText, setSamText] = useState("");
  const [samInstances, setSamInstances] = useState([]);
  const [selectedInstanceIds, setSelectedInstanceIds] = useState([]);
  const samReqIdRef = useRef(0);

  // Live workflow tick state
  const [workflowTick, setWorkflowTick] = useState(0);
  const workflowReceivedAtRef = useRef(performance.now());

  // Canvas & engine refs attached by ViewportStage
  const splatCanvasRef = useRef(null);
  const maskCanvasRef = useRef(null);
  const viewerRef = useRef(null);
  const maskEditorRef = useRef(null);
  const maskEditorEntryIdRef = useRef(null);
  const motionAbortRef = useRef(null);

  // Hybrid engine state synced from ViewportStage
  const [hybridState, setHybridState] = useState({
    viewMode: "hybrid",
    shading: "unlit",
    wireframe: false,
    brightness: 1.0,
    objects: [],
    selectedObjectId: null,
    hoveredObjectId: null,
    projectedTag: null,
    orientation: [0, 0, 0, 1],
    cameraMeta: null,
    fps: null,
    loading: false,
    status: "Idle",
    statusError: false,
    effects: null,
    effectsPlaying: true,
    placingLight: false,
    placeLightKind: "headlight",
    selectedLightId: null,
    instanceCount: 0,
    effectsBusyTask: null,
    flowBrushOpen: false,
    aiWaterFlowAvailable: false,
  });
  const hybridEngineRef = useRef(null);
  const hybridEffectsRef = useRef(null);
  const videoAbortRef = useRef(null);
  const [videoExport, setVideoExport] = useState({
    source: "auto",
    resolution: 1920,
    fps: 30,
    quality: "high",
    durationSec: 6,
    exporting: false,
    phase: "",
    frame: 0,
    totalFrames: 0,
    width: 0,
    height: 0,
    progress: 0,
    previewingCamera: false,
    showPathOverlay: true,
  });
  const videoExportRef = useRef(videoExport);
  videoExportRef.current = videoExport;
  const visPendingRef = useRef({});
  const visTimerRef = useRef(null);
  const placeLightKindRef = useRef("headlight");
  useEffect(() => {
    hybridEffectsRef.current = hybridState.effects;
  }, [hybridState.effects]);
  useEffect(() => {
    placeLightKindRef.current = hybridState.placeLightKind;
  }, [hybridState.placeLightKind]);
  useEffect(() => () => {
    if (visTimerRef.current) clearTimeout(visTimerRef.current);
  }, []);

  const resolveCurrentSceneRef = useCallback(() => {
    const entry = sourcesRef.current.get(selectedIdRef.current);
    if (!entry) return null;
    if (entry.kind === "autosave" && entry.autosaveFolder) {
      return `autosave:${entry.autosaveFolder}`;
    }
    const hybridUrl =
      entry.standaloneHybridUrl || resolveHybridSceneUrl(entry.result?.scene);
    if (hybridUrl) {
      const mAuto = hybridUrl.match(/\/api\/autosaves\/([^/]+)\/hybrid\//);
      if (mAuto) return `autosave:${decodeURIComponent(mAuto[1])}`;
      const mJob = hybridUrl.match(/\/api\/jobs\/([^/]+)\/hybrid\//);
      if (mJob) return decodeURIComponent(mJob[1]);
    }
    return entry.jobId || null;
  }, []);

  const touchDevice = useMemo(
    () =>
      typeof navigator !== "undefined" &&
      (navigator.maxTouchPoints > 0 ||
        (typeof matchMedia === "function" &&
          matchMedia("(pointer: coarse)").matches)),
    [],
  );
  const motionAvailable =
    touchDevice &&
    typeof isSecureContext !== "undefined" &&
    isSecureContext &&
    typeof window !== "undefined" &&
    "DeviceOrientationEvent" in window;

  const syncSources = useCallback(() => {
    setSourceList([...sourcesRef.current.values()].map(cloneSourceSummary));
    workflowReceivedAtRef.current = performance.now();
  }, []);

  const announce = useCallback((text, error = false) => {
    setNotice((prev) =>
      prev.text === text && prev.error === error ? prev : { text, error },
    );
  }, []);

  // Persist theme & accent changes
  const toggleTheme = useCallback(() => {
    setDark((prev) => {
      const next = !prev;
      applyTheme(next);
      return next;
    });
  }, []);

  const selectAccent = useCallback((key) => {
    const safe = applyAccent(key);
    setAccent(safe);
  }, []);

  const toggleLeftDock = useCallback(() => {
    setLeftDockOpen((prev) => {
      const next = !prev;
      writeBoolPref("splat-left-dock", next);
      return next;
    });
  }, []);

  const toggleRightInspector = useCallback(() => {
    setRightInspectorOpen((prev) => {
      const next = !prev;
      writeBoolPref("splat-right-inspector", next);
      return next;
    });
  }, []);

  const toggleZenMode = useCallback(() => {
    setZenMode((prev) => !prev);
  }, []);

  const stopMotion = useCallback(() => {
    motionAbortRef.current?.abort();
    motionAbortRef.current = null;
    setMotionActive(false);
    if (viewerRef.current) viewerRef.current.motionReference = null;
  }, []);

  const syncMaskUi = useCallback(() => {
    const editor = maskEditorRef.current;
    setMaskUi({
      view: editor?.view ?? "overlay",
      tool: editor?.tool ?? "add",
      brushSize: editor?.brushSize ?? 24,
      canUndo: editor?.canUndo() ?? false,
      dirty: editor?.isDirty() ?? false,
      interactionMode: editor?.interactionMode ?? "brush",
      samClickLabel: editor?.samClickLabel ?? 1,
      samPointCount: editor?.samPoints?.length ?? 0,
      hasSamPreview: editor?.hasSamPreview?.() ?? false,
    });
  }, []);

  const clearSamInstanceState = useCallback(() => {
    setSamInstances([]);
    setSelectedInstanceIds([]);
  }, []);

  const handleSamPointsChange = useCallback(
    async (points) => {
      const entry = sourcesRef.current.get(selectedIdRef.current);
      const editor = maskEditorRef.current;
      clearSamInstanceState();
      if (!entry?.jobId || entry.phase !== "awaiting_mask" || !editor) return;
      const reqId = ++samReqIdRef.current;
      if (!points.length) {
        setSamBusy(false);
        editor.setSamPreviewMask(null);
        return;
      }
      setSamBusy(true);
      announce("Refining selection with SAM 3…", false);
      try {
        const blob = await predictSamPoints(entry.jobId, {
          points: points.map((p) => [p.x, p.y]),
          labels: points.map((p) => p.label),
        });
        if (reqId !== samReqIdRef.current) return;
        const alpha = await decodeMaskBlobToAlpha(
          blob,
          editor.width,
          editor.height,
        );
        if (reqId !== samReqIdRef.current) return;
        editor.setSamPreviewMask(alpha);
        announce("Object selected. Choose Add, Remove, or Replace.", false);
      } catch (err) {
        if (reqId !== samReqIdRef.current) return;
        announce(err.message, true);
      } finally {
        if (reqId === samReqIdRef.current) setSamBusy(false);
      }
    },
    [announce, clearSamInstanceState],
  );

  const handleSamPointsChangeRef = useRef(handleSamPointsChange);
  handleSamPointsChangeRef.current = handleSamPointsChange;

  const ensureMaskEditor = useCallback(() => {
    if (maskEditorRef.current) return maskEditorRef.current;
    if (!maskCanvasRef.current) return null;
    const editor = new MaskEditor(maskCanvasRef.current, {
      onChange: () => syncMaskUi(),
      onSamPointsChange: (pts) => void handleSamPointsChangeRef.current(pts),
    });
    maskEditorRef.current = editor;
    return editor;
  }, [syncMaskUi]);

  const loadMaskForEntry = useCallback(
    async (entry) => {
      const version = selectionVersionRef.current;
      maskEditorEntryIdRef.current = null;
      // Wait one tick if the mask canvas is about to mount.
      await Promise.resolve();
      const editor = ensureMaskEditor();
      if (!editor) return;
      try {
        if (entry.maskState) {
          editor.restoreState(entry.maskState);
        } else {
          const [photoImg, maskImg] = await Promise.all([
            loadImageElement(entry.url),
            loadImageElement(entry.maskUrl),
          ]);
          if (
            version !== selectionVersionRef.current ||
            selectedIdRef.current !== entry.id
          ) {
            return;
          }
          editor.load(photoImg, maskImg);
        }
        if (
          version !== selectionVersionRef.current ||
          selectedIdRef.current !== entry.id
        ) {
          return;
        }
        maskEditorEntryIdRef.current = entry.id;
        editor.setEdgeParams(entry.edgeGrow ?? 0, entry.edgeFeather ?? 1);
        editor.setDefocusStrength(entry.defocusStrength ?? 0.5);
        setViewTab("mask");
        syncMaskUi();
      } catch (err) {
        maskEditorEntryIdRef.current = null;
        if (
          version === selectionVersionRef.current &&
          selectedIdRef.current === entry.id
        ) {
          announce(err.message, true);
        }
      }
    },
    [announce, ensureMaskEditor, syncMaskUi],
  );

  const showResultInViewer = useCallback(
    async (entry, preferredTab = "scene") => {
      const version = selectionVersionRef.current;
      if (!entry.result || !splatCanvasRef.current) return;
      const { scene, blob } = entry.result;
      try {
        const [data, mod] = await Promise.all([
          blob.arrayBuffer(),
          viewerRef.current ? null : import("../../../web/viewer.js"),
        ]);
        if (version !== selectionVersionRef.current) return;
        if (!viewerRef.current) {
          viewerRef.current = new mod.SplatViewer(
            splatCanvasRef.current,
            (message) => {
              announce(message, true);
            },
            (z) => setZoomState(z),
          );
        }
        viewerRef.current.setScene(scene, data);
        const camMode = entry.cameraMode === "free" ? "free" : "framed";
        entry.cameraMode = camMode;
        viewerRef.current.setCameraMode(camMode);
        if (scene.width && scene.height) {
          setPhotoAspect(scene.width / scene.height);
        }
        const hybridUrl = resolveHybridSceneUrl(scene);
        if (preferredTab === "hybrid" && hybridUrl) {
          setViewTab("hybrid");
        } else {
          setViewTab("scene");
          viewerRef.current.invalidate();
        }
        syncSources();
      } catch (err) {
        if (version === selectionVersionRef.current) {
          announce(err.message, true);
        }
      }
    },
    [announce, syncSources],
  );

  const refreshAutosaves = useCallback(async () => {
    try {
      const data = await fetchAutosaves();
      setAutosaves({
        enabled: Boolean(data.enabled),
        loading: false,
        items: Array.isArray(data.items) ? data.items : [],
      });
    } catch {
      setAutosaves({ enabled: false, loading: false, items: [] });
    }
  }, []);

  const finalizeScene = useCallback(
    async (entry, scene, builtIn) => {
      const seconds = (builtIn ? scene.workflow : entry.workflow)?.seconds ?? {};
      entry.progress = builtIn ? null : 94;
      entry.message = "Loading the 3D scene…";
      entry.workflow = { current: "preview", seconds };
      if (entry.id === selectedIdRef.current) {
        syncSources();
        announce(entry.message, false);
      }
      const previewStart = performance.now();
      const fetchUrl = scene.viewer_url || scene.url;
      const response = await fetch(fetchUrl);
      if (!response.ok) throw new Error("The scene file could not be loaded.");
      const blob = await response.blob();
      const isSpv1 =
        blob.size >= 64 && (await blob.slice(0, 4).text()) === "SPV1";
      if (
        !isSpv1 &&
        (!Number.isSafeInteger(scene.splats) ||
          scene.splats <= 0 ||
          blob.size !== scene.splats * 32)
      ) {
        throw new Error("The scene data is incomplete.");
      }
      const objectUrl = scene.viewer_url ? null : URL.createObjectURL(blob);
      entry.phase = "ready";
      entry.result = {
        scene,
        blob,
        url: scene.viewer_url ? scene.url : objectUrl,
        objectUrl,
      };
      entry.workflow = {
        current: null,
        seconds: {
          ...seconds,
          preview: (performance.now() - previewStart) / 1000,
        },
      };
      const backendName = String(scene.backend || "autosave").toUpperCase();
      const inference = predictInferenceSeconds(scene);
      const timeText = Number.isFinite(inference)
        ? `${inference.toFixed(1)} s inference on ${backendName}`
        : `Ready on ${backendName}`;
      entry.message = builtIn
        ? "Example scene ready."
        : `Scene ready. ${timeText}.`;
      if (entry.id === selectedIdRef.current) {
        announce(entry.message, false);
      }
    },
    [announce, syncSources],
  );

  const pollJob = useCallback(
    async (entry, initialJob) => {
      let job = initialJob;
      while (
        job.phase !== "ready" &&
        job.phase !== "error" &&
        job.phase !== "awaiting_mask"
      ) {
        entry.workflow = job.workflow ?? entry.workflow;
        entry.progress = job.progress;
        entry.message = PHASE_MESSAGES[job.phase] ?? entry.message;
        if (entry.id === selectedIdRef.current) {
          syncSources();
          announce(entry.message, false);
        }
        await new Promise((resolve) => setTimeout(resolve, 650));
        job = await fetchJob(job.id);
      }
      entry.workflow = job.workflow ?? EMPTY_WORKFLOW;
      if (job.phase === "error") throw new Error(job.detail);
      return job;
    },
    [announce, syncSources],
  );

  const runGeneration = useCallback(
    async (entryId) => {
      const targetId = entryId ?? selectedIdRef.current;
      const entry = sourcesRef.current.get(targetId);
      if (!entry) return;
      const builtIn = entry.id === "example" && serverRef.current.example;
      if (
        entry.pending ||
        entry.result ||
        entry.phase === "awaiting_mask" ||
        (!builtIn && (!serverRef.current.ready || activeGenIdRef.current))
      ) {
        return;
      }
      const runMode = builtIn ? "full" : selectedMode;
      if (!builtIn) activeGenIdRef.current = entry.id;
      entry.mode = runMode;
      entry.pending = true;
      entry.phase = "uploading";
      entry.error = "";
      entry.progress = null;
      entry.message = builtIn
        ? "Loading the example scene…"
        : "Uploading image…";
      entry.workflow = builtIn
        ? EMPTY_WORKFLOW
        : { current: "upload", seconds: {} };
      syncSources();
      if (entry.id === selectedIdRef.current) {
        announce(entry.message, false);
      }

      try {
        if (builtIn) {
          const scene = await fetchExampleManifest();
          await finalizeScene(entry, scene, true);
        } else {
          let uploadBody = entry.file;
          let uploadName = entry.name;
          if (!uploadBody && entry.id === "example") {
            const resp = await fetch(SAMPLE_URL);
            if (!resp.ok) {
              throw new Error("Could not load the built-in example image.");
            }
            uploadBody = await resp.blob();
            uploadName = "example.webp";
          }
          const initialJob = await createGenerationJob(uploadBody, {
            mode: runMode,
            quality: fullQuality,
            autoObjects: fullAutoObjects,
            exportMeshes: fullExportMeshes,
            objectPreset: fullObjectPreset,
            filename: uploadName,
          });
          entry.jobId = initialJob.id;
          const job = await pollJob(entry, initialJob);
          if (job.phase === "awaiting_mask") {
            entry.phase = "awaiting_mask";
            entry.maskUrl = job.mask_url;
            entry.maskMeta = job.mask_meta ?? {};
            entry.edgeGrow = 0;
            entry.edgeFeather = 1;
            entry.inpaintBg = true;
            entry.defocusStrength = 0.5;
            entry.exportingFocus = false;
            entry.maskState = undefined;
            entry.progress = undefined;
            entry.message = "Review the subject mask, then click Reconstruct 3D.";
            syncSources();
            if (entry.id === selectedIdRef.current) {
              announce(entry.message, false);
              void loadMaskForEntry(entry);
            }
            return;
          }
          await finalizeScene(entry, job.scene, false);
          if (job.scene?.autosave_dir) void refreshAutosaves();
        }
      } catch (err) {
        entry.phase = "error";
        entry.workflow = { ...entry.workflow, current: null };
        entry.error = err.message;
        if (entry.id === selectedIdRef.current) announce(err.message, true);
      } finally {
        entry.pending = false;
        if (activeGenIdRef.current === entry.id) activeGenIdRef.current = null;
        syncSources();
        if (entry.id === selectedIdRef.current && entry.result) {
          void showResultInViewer(entry, "scene");
        }
      }
    },
    [
      announce,
      finalizeScene,
      fullAutoObjects,
      fullExportMeshes,
      fullObjectPreset,
      fullQuality,
      loadMaskForEntry,
      pollJob,
      refreshAutosaves,
      selectedMode,
      showResultInViewer,
      syncSources,
    ],
  );

  const reconstructEntry = useCallback(
    async (targetMode) => {
      const entry = sourcesRef.current.get(selectedIdRef.current);
      if (
        !entry?.jobId ||
        entry.phase !== "awaiting_mask" ||
        entry.pending ||
        activeGenIdRef.current
      ) {
        return;
      }
      if (maskEditorRef.current && maskEditorEntryIdRef.current === entry.id) {
        entry.maskState = maskEditorRef.current.exportState();
      }
      samReqIdRef.current += 1;
      setSamBusy(false);
      activeGenIdRef.current = entry.id;
      entry.mode = targetMode;
      entry.pending = true;
      entry.phase = "queued";
      entry.error = "";
      entry.progress = 12;
      entry.message = "Starting 3D reconstruction…";
      setViewTab("photo");
      syncSources();
      announce(entry.message, false);

      try {
        let initialJob;
        if (targetMode === "full") {
          initialJob = await reconstructJobJson(entry.jobId, {
            mode: "full",
            quality: fullQuality,
            auto_objects: fullAutoObjects,
            export_meshes: fullExportMeshes,
            object_preset: fullObjectPreset,
          });
        } else if (maskEditorRef.current?.isDirty()) {
          const maskBlob = await maskEditorRef.current.exportMaskBlob();
          const form = new FormData();
          form.append("mode", targetMode);
          form.append("edge_grow", String(entry.edgeGrow ?? 0));
          form.append("edge_feather", String(entry.edgeFeather ?? 1));
          form.append("inpaint_bg", String(entry.inpaintBg ?? true));
          form.append("mask", maskBlob, "mask.png");
          initialJob = await reconstructJobMultipart(entry.jobId, form);
        } else {
          initialJob = await reconstructJobJson(entry.jobId, {
            mode: targetMode,
            edge_grow: entry.edgeGrow ?? 0,
            edge_feather: entry.edgeFeather ?? 1,
            inpaint_bg: entry.inpaintBg ?? true,
          });
        }
        const job = await pollJob(entry, initialJob);
        await finalizeScene(entry, job.scene, false);
        if (job.scene?.autosave_dir) void refreshAutosaves();
      } catch (err) {
        entry.phase = "error";
        entry.workflow = { ...entry.workflow, current: null };
        entry.error = err.message;
        if (entry.id === selectedIdRef.current) announce(err.message, true);
      } finally {
        entry.pending = false;
        if (activeGenIdRef.current === entry.id) activeGenIdRef.current = null;
        syncSources();
        if (entry.id === selectedIdRef.current && entry.result) {
          void showResultInViewer(entry, "scene");
        }
      }
    },
    [
      announce,
      finalizeScene,
      fullAutoObjects,
      fullExportMeshes,
      fullObjectPreset,
      fullQuality,
      pollJob,
      refreshAutosaves,
      showResultInViewer,
      syncSources,
      clearSamInstanceState,
    ],
  );

  const selectSource = useCallback(
    (entryId, loadExample = true) => {
      const next = sourcesRef.current.get(entryId);
      if (!next) return;
      const prev = sourcesRef.current.get(selectedIdRef.current);
      if (
        prev &&
        prev !== next &&
        prev.phase === "awaiting_mask" &&
        maskEditorRef.current &&
        maskEditorEntryIdRef.current === prev.id
      ) {
        prev.maskState = maskEditorRef.current.exportState();
      }
      maskEditorEntryIdRef.current = null;
      samReqIdRef.current += 1;
      setSamBusy(false);
      clearSamInstanceState();
      selectedIdRef.current = next.id;
      setSelectedId(next.id);
      selectionVersionRef.current += 1;
      setCompareOpacity(0);
      stopMotion();

      if (next.phase === "awaiting_mask" && next.mode === "layered") {
        setSelectedMode("layered");
      }

      if (next.kind === "standalone-hybrid") {
        setViewTab("hybrid");
        announce("", false);
        syncSources();
        return;
      }

      const defaultTab = next.result
        ? "scene"
        : next.phase === "awaiting_mask"
          ? "mask"
          : "photo";
      setViewTab(defaultTab);
      if (next.error) announce(next.error, true);
      else announce(next.message || "", false);
      syncSources();

      if (next.result) void showResultInViewer(next, "scene");
      else if (next.phase === "awaiting_mask") void loadMaskForEntry(next);
      else if (next.id === "example" && loadExample && serverRef.current.example) {
        void runGeneration("example");
      }
    },
    [announce, clearSamInstanceState, loadMaskForEntry, runGeneration, showResultInViewer, stopMotion, syncSources],
  );

  const importSplatEntry = useCallback(
    async (entry) => {
      entry.pending = true;
      entry.phase = "uploading";
      entry.error = "";
      entry.progress = null;
      entry.message = "Importing splat file…";
      entry.workflow = { current: "upload", seconds: {} };
      syncSources();
      if (entry.id === selectedIdRef.current) announce(entry.message, false);

      try {
        const job = await importSplatFile(entry.file);
        entry.jobId = job.id;
        entry.workflow = job.workflow ?? EMPTY_WORKFLOW;
        await finalizeScene(entry, job.scene, false);
        entry.cameraMode =
          job.scene.default_camera_mode === "free" ? "free" : "framed";
        entry.message = `Imported ${job.scene.splats.toLocaleString()} splats.`;
        if (entry.id === selectedIdRef.current) announce(entry.message, false);
      } catch (err) {
        entry.phase = "error";
        entry.workflow = { ...entry.workflow, current: null };
        entry.error = err.message;
        if (entry.id === selectedIdRef.current) announce(err.message, true);
      } finally {
        entry.pending = false;
        syncSources();
        if (entry.id === selectedIdRef.current && entry.result) {
          void showResultInViewer(entry, "scene");
        }
      }
    },
    [announce, finalizeScene, showResultInViewer, syncSources],
  );

  const chooseFiles = useCallback(
    (files) => {
      if (!files?.length) return;
      let firstId = null;
      let skipped = 0;
      const maxImport = serverRef.current.max_import_bytes || 1_500_000_000;
      const maxBytes = serverRef.current.max_bytes || 20 * 1024 * 1024;
      const splatEntries = [];
      for (const file of files) {
        if (isSplatFile(file)) {
          if (!file.size || file.size > maxImport) {
            skipped += 1;
            continue;
          }
          const id = String(++nextIdRef.current);
          const entry = {
            id,
            file,
            name: file.name,
            url: null,
            kind: "splat",
            mode: "import",
            phase: "idle",
            workflow: EMPTY_WORKFLOW,
          };
          sourcesRef.current.set(id, entry);
          splatEntries.push(entry);
          firstId ??= id;
          continue;
        }
        if (
          !file.size ||
          file.size > maxBytes ||
          (file.type &&
            !["image/jpeg", "image/png", "image/webp"].includes(file.type))
        ) {
          skipped += 1;
          continue;
        }
        const id = String(++nextIdRef.current);
        const entry = {
          id,
          file,
          name: file.name,
          url: URL.createObjectURL(file),
          kind: "photo",
          mode: selectedMode,
          phase: "idle",
          workflow: EMPTY_WORKFLOW,
        };
        sourcesRef.current.set(id, entry);
        firstId ??= id;
      }
      syncSources();
      if (firstId) selectSource(firstId);
      for (const entry of splatEntries) void importSplatEntry(entry);
      if (skipped) {
        announce(
          `Skipped ${skipped} ${skipped === 1 ? "file" : "files"}. Choose JPEG/PNG/WebP (up to 20 MB) or .ply/.splat/.spv1 (up to 1.5 GB).`,
          true,
        );
      }
    },
    [announce, importSplatEntry, selectSource, selectedMode, syncSources],
  );

  const removeSource = useCallback(
    (entryId) => {
      const entry = sourcesRef.current.get(entryId);
      if (!entry || entry.id === "example" || entry.kind === "standalone-hybrid" || entry.pending) {
        return;
      }
      const shouldDeleteJob =
        entry.jobId &&
        (entry.phase === "awaiting_mask" ||
          entry.kind === "splat" ||
          entry.kind === "autosave-import");
      if (shouldDeleteJob) void deleteJob(entry.jobId);
      sourcesRef.current.delete(entry.id);
      if (entry.url?.startsWith("blob:")) URL.revokeObjectURL(entry.url);
      if (entry.result?.objectUrl) URL.revokeObjectURL(entry.result.objectUrl);
      if (entry.id === selectedIdRef.current) {
        const fallback = [...sourcesRef.current.values()].at(-1);
        if (fallback) selectSource(fallback.id, false);
      } else {
        syncSources();
      }
    },
    [selectSource, syncSources],
  );

  const applyLoadedAutosave = useCallback(
    async (entry, data, message) => {
      entry.name = data.name || entry.name;
      entry.url = data.source_url || null;
      entry.mode = data.mode || "full";
      entry.workflow = data.workflow ?? EMPTY_WORKFLOW;
      await finalizeScene(entry, data.scene, false);
      entry.cameraMode =
        data.scene.default_camera_mode === "free" ? "free" : "framed";
      entry.message = message;
      if (entry.id === selectedIdRef.current) announce(message, false);
    },
    [announce, finalizeScene],
  );

  const loadAutosaveFolder = useCallback(
    async (folder) => {
      if (!folder) return;
      const existing = [...sourcesRef.current.values()].find(
        (item) => item.autosaveFolder === folder,
      );
      if (existing) {
        selectSource(existing.id);
        return;
      }
      const id = String(++nextIdRef.current);
      const entry = {
        id,
        file: null,
        name: folder,
        url: null,
        kind: "autosave",
        autosaveFolder: folder,
        mode: "full",
        pending: true,
        phase: "uploading",
        error: "",
        progress: null,
        message: "Loading saved scene…",
        workflow: EMPTY_WORKFLOW,
      };
      sourcesRef.current.set(id, entry);
      syncSources();
      selectSource(id);
      try {
        const data = await fetchAutosaveFolder(folder);
        await applyLoadedAutosave(
          entry,
          data,
          `Loaded saved scene ${data.name || folder}.`,
        );
      } catch (err) {
        entry.phase = "error";
        entry.workflow = { ...entry.workflow, current: null };
        entry.error = err.message;
        if (entry.id === selectedIdRef.current) announce(err.message, true);
      } finally {
        entry.pending = false;
        syncSources();
        if (entry.id === selectedIdRef.current && entry.result) {
          const preferred = resolveHybridSceneUrl(entry.result.scene)
            ? "hybrid"
            : "scene";
          void showResultInViewer(entry, preferred);
        }
      }
    },
    [announce, applyLoadedAutosave, selectSource, showResultInViewer, syncSources],
  );

  const importAutosaveFiles = useCallback(
    async (fileList) => {
      const rawFiles = [...(fileList || [])];
      if (!rawFiles.length) return;
      const firstRel = (rawFiles[0].webkitRelativePath || "").replace(/\\/g, "/");
      const topPrefix = firstRel.includes("/")
        ? firstRel.split("/", 1)[0]
        : "autosave";
      const form = new FormData();
      let kept = 0;
      for (const file of rawFiles) {
        const rawRel = (file.webkitRelativePath || file.name).replace(/\\/g, "/");
        const rel =
          topPrefix && rawRel.startsWith(`${topPrefix}/`)
            ? rawRel.slice(topPrefix.length + 1)
            : rawRel;
        if (
          !AUTOSAVE_ALLOWED_TOP.test(rel) &&
          !AUTOSAVE_ALLOWED_HYBRID.test(rel)
        ) {
          continue;
        }
        form.append("paths", rel);
        form.append("files", file, file.name);
        kept += 1;
      }
      if (!kept) {
        announce(
          "Selected folder does not contain recognized autosave files.",
          true,
        );
        return;
      }
      const id = String(++nextIdRef.current);
      const entry = {
        id,
        file: null,
        name: topPrefix || "autosave",
        url: null,
        kind: "autosave-import",
        mode: "full",
        pending: true,
        phase: "uploading",
        error: "",
        progress: null,
        message: "Loading autosave folder…",
        workflow: { current: "upload", seconds: {} },
      };
      sourcesRef.current.set(id, entry);
      syncSources();
      selectSource(id);
      try {
        const data = await uploadAutosaveFolder(topPrefix || "autosave", form);
        entry.jobId = data.id;
        await applyLoadedAutosave(
          entry,
          data,
          `Loaded autosave folder ${data.name || topPrefix}.`,
        );
      } catch (err) {
        entry.phase = "error";
        entry.workflow = { ...entry.workflow, current: null };
        entry.error = err.message;
        if (entry.id === selectedIdRef.current) announce(err.message, true);
      } finally {
        entry.pending = false;
        syncSources();
        if (entry.id === selectedIdRef.current && entry.result) {
          const preferred = resolveHybridSceneUrl(entry.result.scene)
            ? "hybrid"
            : "scene";
          void showResultInViewer(entry, preferred);
        }
      }
    },
    [announce, applyLoadedAutosave, selectSource, showResultInViewer, syncSources],
  );

  // Camera & viewer actions
  const setCameraMode = useCallback(
    (nextMode) => {
      const entry = sourcesRef.current.get(selectedIdRef.current);
      if (!entry?.result) return;
      const safe = nextMode === "free" ? "free" : "framed";
      entry.cameraMode = safe;
      viewerRef.current?.setCameraMode(safe);
      syncSources();
    },
    [syncSources],
  );

  const resetView = useCallback(() => {
    if (viewTab === "hybrid") {
      hybridEngineRef.current?.resetCamera();
    } else if (viewTab === "scene") {
      viewerRef.current?.reset();
    }
  }, [viewTab]);

  const zoomIn = useCallback(() => viewerRef.current?.magnify(1.25), []);
  const zoomOut = useCallback(() => viewerRef.current?.magnify(1 / 1.25), []);
  const zoomReset = useCallback(() => viewerRef.current?.resetZoom(), []);

  const toggleMotion = useCallback(async () => {
    if (motionAbortRef.current) {
      stopMotion();
      return;
    }
    if (!motionAvailable || viewTab !== "scene" || !viewerRef.current) return;
    const session = new AbortController();
    motionAbortRef.current = session;
    try {
      if (
        typeof DeviceOrientationEvent.requestPermission === "function" &&
        (await DeviceOrientationEvent.requestPermission()) !== "granted"
      ) {
        throw new Error(
          "Phone motion was denied. Drag the scene to see the depth effect.",
        );
      }
      if (session.signal.aborted) return;
      setMotionActive(true);
      const timeout = setTimeout(() => {
        stopMotion();
        announce("No motion data available. Drag to explore depth.", false);
      }, 3200);
      session.signal.addEventListener("abort", () => clearTimeout(timeout), {
        once: true,
      });
      window.addEventListener(
        "deviceorientation",
        (evt) => {
          if (!Number.isFinite(evt.beta) || !Number.isFinite(evt.gamma)) return;
          clearTimeout(timeout);
          viewerRef.current?.applyDeviceTilt(
            evt.beta,
            evt.gamma,
            window.screen?.orientation?.angle ?? window.orientation ?? 0,
          );
        },
        { signal: session.signal },
      );
    } catch (err) {
      if (session.signal.aborted) return;
      stopMotion();
      announce(err.message || "Phone motion is unavailable.", true);
    }
  }, [announce, motionAvailable, stopMotion, viewTab]);

  // Exports
  const downloadPly = useCallback(async () => {
    const entry = sourcesRef.current.get(selectedIdRef.current);
    const scene = entry?.result?.scene;
    if (!scene?.ply_url || entry.exporting) return;
    let url = scene.ply_url;
    entry.exporting = true;
    syncSources();
    announce("Preparing the full PLY scene…", false);
    try {
      if (scene.prepare_ply_url) {
        const res = await preparePlyExport(scene.prepare_ply_url);
        url = res.url;
      }
      const link = document.createElement("a");
      link.href = url;
      const base = entry.name.replace(/\.[^.]+$/, "") || "scene";
      link.download = `${base}.ply`;
      document.body.append(link);
      link.click();
      link.remove();
      announce("PLY download started.", false);
    } catch (err) {
      announce(err.message, true);
    } finally {
      entry.exporting = false;
      syncSources();
    }
  }, [announce, syncSources]);

  const setVideoExportOption = useCallback((key, value) => {
    setVideoExport((prev) => ({ ...prev, [key]: value }));
    if (key === "durationSec") {
      const sec = Math.max(1, Number(value) || 6);
      const cur = hybridEffectsRef.current;
      if (cur) {
        const next = { ...cur, loop_duration_s: sec };
        hybridEffectsRef.current = next;
        setHybridState((prev) => ({ ...prev, effects: next }));
        hybridEngineRef.current?.applyEffects(next);
      }
      if (videoExportRef.current.previewingCamera) {
        const motion = normalizeCameraMotion(
          hybridEffectsRef.current?.camera_motion || DEFAULT_CAMERA_MOTION,
        );
        hybridEngineRef.current?.setCameraPreview(motion, true, sec);
      }
    }
  }, []);

  const cancelVideoExport = useCallback(() => {
    videoAbortRef.current?.abort();
  }, []);

  const downloadVideo = useCallback(async () => {
    const entry = sourcesRef.current.get(selectedIdRef.current);
    if (!entry || videoExportRef.current.exporting) return;
    const hasHybrid = Boolean(
      entry.standaloneHybridUrl || resolveHybridSceneUrl(entry.result?.scene),
    );
    const hasScene = Boolean(entry.result);
    if (!hasHybrid && !hasScene) return;

    const opts = videoExportRef.current;
    const useHybrid =
      hasHybrid && (opts.source !== "scene" || !hasScene);
    const motion = normalizeCameraMotion(
      hybridEffectsRef.current?.camera_motion || DEFAULT_CAMERA_MOTION,
    );
    const timeline = resolveMotionTimeline(opts.durationSec, motion);
    const totalLabel = `${timeline.totalDurationSec.toFixed(1).replace(/\.0$/, "")}s`;
    const overlayImageUrl =
      entry.url && entry.kind !== "splat" ? entry.url : null;

    const abortController = new AbortController();
    videoAbortRef.current = abortController;
    entry.exportingVideo = true;
    entry.videoProgress = 0;
    setVideoExport((prev) => ({
      ...prev,
      exporting: true,
      phase: "rendering",
      frame: 0,
      totalFrames: Math.max(2, Math.round(timeline.totalDurationSec * opts.fps)),
      width: 0,
      height: 0,
      progress: 0,
    }));
    syncSources();

    const baseName = (entry.name || "scene").replace(/\.[^.]+$/, "") || "scene";
    try {
      let result;
      if (useHybrid) {
        if (viewTab !== "hybrid") {
          setViewTab("hybrid");
          await new Promise((r) => setTimeout(r, 120));
        }
        const engine = hybridEngineRef.current;
        if (!engine) {
          throw new Error("Hybrid 3D viewport is not ready yet.");
        }
        announce(
          `Exporting ${totalLabel} Hybrid 3D MP4 (${opts.quality === "ultra" ? "Ultra CRF 14" : "High"})…`,
          false,
        );
        result = await exportHybridVideo(engine, {
          cameraMotion: motion,
          durationSec: opts.durationSec,
          fps: opts.fps,
          resolution: opts.resolution,
          quality: opts.quality,
          overlayImageUrl,
          ffmpegAvailable: Boolean(server.ffmpeg_available),
          signal: abortController.signal,
          onProgress: (info) => {
            entry.videoProgress = info.progress ?? 0;
            setVideoExport((prev) => ({
              ...prev,
              phase: info.phase || "rendering",
              frame: info.frame ?? 0,
              totalFrames: info.totalFrames ?? prev.totalFrames,
              width: info.width ?? prev.width,
              height: info.height ?? prev.height,
              progress: info.progress ?? prev.progress,
            }));
            syncSources();
          },
        });
      } else {
        if (viewTab !== "scene") {
          setViewTab("scene");
          await new Promise((r) => setTimeout(r, 80));
        }
        if (!viewerRef.current?.scene) {
          throw new Error("Load a 3D scene before exporting a video.");
        }
        announce(`Exporting ${totalLabel} 3D Splat MP4…`, false);
        result = await (await import("../../../web/video_export.js")).recordLoopVideo(
          viewerRef.current,
          {
            durationMs: opts.durationSec * 1000,
            fps: opts.fps,
            maxEdge: opts.resolution,
            preset: motion.mode === "preset" ? motion.preset : "subtle_drift",
            intensity: motion.intensity,
            startHoldSec: motion.start_hold_s,
            endHoldSec: motion.end_hold_s,
            overlayImageUrl,
            overlayTransition: motion.overlay_transition,
            signal: abortController.signal,
            onProgress: (p) => {
              entry.videoProgress = p;
              setVideoExport((prev) => ({
                ...prev,
                phase: "rendering",
                progress: p,
              }));
              syncSources();
            },
          },
        );
      }

      const url = URL.createObjectURL(result.blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `${baseName}-loop.${result.ext}`;
      document.body.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      announce(`Exported ${baseName}-loop.${result.ext}.`, false);
      setHybridState((prev) => ({
        ...prev,
        status: `Exported ${baseName}-loop.${result.ext}`,
        statusError: false,
      }));
    } catch (err) {
      const msg =
        err?.name === "AbortError"
          ? "Video export cancelled."
          : err?.message || "Video export failed.";
      announce(msg, err?.name !== "AbortError");
      setHybridState((prev) => ({
        ...prev,
        status: msg,
        statusError: err?.name !== "AbortError",
      }));
    } finally {
      videoAbortRef.current = null;
      entry.exportingVideo = false;
      entry.videoProgress = 0;
      setVideoExport((prev) => ({
        ...prev,
        exporting: false,
        phase: "",
        frame: 0,
        progress: 0,
      }));
      syncSources();
    }
  }, [announce, server.ffmpeg_available, syncSources, viewTab]);

  const exportFocusImage = useCallback(async () => {
    const entry = sourcesRef.current.get(selectedIdRef.current);
    if (
      !entry?.jobId ||
      entry.phase !== "awaiting_mask" ||
      entry.pending ||
      entry.exportingFocus
    ) {
      return;
    }
    entry.exportingFocus = true;
    syncSources();
    announce("Rendering full-resolution focus PNG…", false);
    try {
      const strength = clampDefocusStrength(entry.defocusStrength ?? 0.5);
      const edgeGrow = entry.edgeGrow ?? 0;
      const edgeFeather = entry.edgeFeather ?? 1;
      let blob;
      if (maskEditorRef.current?.isDirty()) {
        const maskBlob = await maskEditorRef.current.exportMaskBlob();
        const form = new FormData();
        form.append("defocus_strength", String(strength));
        form.append("edge_grow", String(edgeGrow));
        form.append("edge_feather", String(edgeFeather));
        form.append("mask", maskBlob, "mask.png");
        blob = await exportFocusImageMultipart(entry.jobId, form);
      } else {
        blob = await exportFocusImageJson(entry.jobId, {
          defocus_strength: strength,
          edge_grow: edgeGrow,
          edge_feather: edgeFeather,
        });
      }
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      const base = entry.name.replace(/\.[^.]+$/, "") || "photo";
      link.download = `${base}-focus.png`;
      document.body.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      announce("Focus image PNG downloaded.", false);
    } catch (err) {
      announce(err.message, true);
    } finally {
      entry.exportingFocus = false;
      syncSources();
    }
  }, [announce, clearSamInstanceState, syncSources]);

  const refineWithBiRefNet = useCallback(async () => {
    const entry = sourcesRef.current.get(selectedIdRef.current);
    const editor = maskEditorRef.current;
    if (
      !entry?.jobId ||
      entry.phase !== "awaiting_mask" ||
      entry.pending ||
      !editor ||
      birefBusy
    ) {
      return;
    }
    samReqIdRef.current += 1;
    setSamBusy(false);
    clearSamInstanceState();
    editor.clearSamSelection();
    setBirefBusy(true);
    announce("Refining subject edges with BiRefNet…", false);
    try {
      let blob;
      if (editor.isDirty()) {
        const maskBlob = await editor.exportMaskBlob();
        const form = new FormData();
        form.append("mask", maskBlob, "mask.png");
        blob = await refineMaskBiRefNetMultipart(entry.jobId, form);
      } else {
        blob = await refineMaskBiRefNetJson(entry.jobId);
      }
      const alpha = await decodeMaskBlobToAlpha(
        blob,
        editor.width,
        editor.height,
      );
      if (editor.replaceWorkingMask(alpha)) {
        announce("Subject edges refined with BiRefNet.", false);
      }
    } catch (err) {
      announce(err.message, true);
    } finally {
      setBirefBusy(false);
    }
  }, [announce, birefBusy, clearSamInstanceState]);

  const applySelectedInstances = useCallback(
    (instances, ids) => {
      const editor = maskEditorRef.current;
      if (!editor) return;
      const selected = instances
        .filter((item) => ids.includes(item.index))
        .map((item) => item.alpha);
      if (!selected.length) {
        editor.setSamPreviewMask(null);
        return;
      }
      editor.setSamPreviewMask(
        unionMasks(selected, editor.width * editor.height),
      );
    },
    [],
  );

  const runSamText = useCallback(
    async (rawText) => {
      const entry = sourcesRef.current.get(selectedIdRef.current);
      const editor = maskEditorRef.current;
      const prompt = String(rawText ?? "").trim();
      if (!entry?.jobId || entry.phase !== "awaiting_mask" || !editor || !prompt) {
        return;
      }
      const reqId = ++samReqIdRef.current;
      editor.clearSamSelection();
      clearSamInstanceState();
      setSamBusy(true);
      announce(`Finding "${prompt}" with SAM 3…`, false);
      try {
        const res = await predictSamText(entry.jobId, {
          text: prompt,
          threshold: 0.45,
        });
        if (reqId !== samReqIdRef.current) return;
        const rawList = Array.isArray(res.instances) ? res.instances : [];
        if (!rawList.length) {
          announce(`No matching objects found for "${prompt}".`, false);
          return;
        }
        const loaded = await Promise.all(
          rawList.map(async (inst) => {
            const blob = await fetchMaskBlob(inst.mask_url);
            const alpha = await decodeMaskBlobToAlpha(
              blob,
              editor.width,
              editor.height,
            );
            return { ...inst, alpha };
          }),
        );
        if (reqId !== samReqIdRef.current) return;
        const allIds = loaded.map((inst) => inst.index);
        setSamInstances(loaded);
        setSelectedInstanceIds(allIds);
        applySelectedInstances(loaded, allIds);
        announce(
          `Found ${loaded.length} ${loaded.length === 1 ? "instance" : "instances"} for "${prompt}".`,
          false,
        );
      } catch (err) {
        if (reqId !== samReqIdRef.current) return;
        announce(err.message, true);
      } finally {
        if (reqId === samReqIdRef.current) setSamBusy(false);
      }
    },
    [announce, applySelectedInstances, clearSamInstanceState],
  );

  // Mask actions
  const maskAction = useCallback(
    (action, value) => {
      const entry = sourcesRef.current.get(selectedIdRef.current);
      if (!entry || entry.phase !== "awaiting_mask") return;
      const editor = maskEditorRef.current;
      if (action === "view") {
        editor?.setView(value);
        syncMaskUi();
      } else if (action === "tool") {
        editor?.setTool(value);
        syncMaskUi();
      } else if (action === "interactionMode") {
        editor?.setInteractionMode(value);
        syncMaskUi();
      } else if (action === "samHoverAction") {
        editor?.setSamHoverAction(value ?? null);
      } else if (action === "samClickLabel") {
        editor?.setSamClickLabel(value);
        syncMaskUi();
      } else if (action === "samUndoPoint") {
        editor?.removeLastSamPoint();
      } else if (action === "samClear") {
        samReqIdRef.current += 1;
        setSamBusy(false);
        clearSamInstanceState();
        editor?.clearSamSelection();
      } else if (action === "samApply") {
        const mode =
          value === "remove" || value === "replace" ? value : "add";
        samReqIdRef.current += 1;
        setSamBusy(false);
        if (editor?.applySamSelection(mode)) {
          clearSamInstanceState();
          const msg =
            mode === "remove"
              ? "Removed selection from subject."
              : mode === "replace"
                ? "Replaced subject with selection."
                : "Added selection to subject.";
          announce(msg, false);
        }
      } else if (action === "samText") {
        setSamText(String(value ?? ""));
      } else if (action === "samToggleInstance") {
        setSelectedInstanceIds((prev) => {
          const next = prev.includes(value)
            ? prev.filter((id) => id !== value)
            : [...prev, value];
          applySelectedInstances(samInstances, next);
          return next;
        });
      } else if (action === "samSelectAllInstances") {
        const all = samInstances.map((inst) => inst.index);
        setSelectedInstanceIds(all);
        applySelectedInstances(samInstances, all);
      } else if (action === "samSelectNoneInstances") {
        setSelectedInstanceIds([]);
        applySelectedInstances(samInstances, []);
      } else if (action === "brushSize") {
        editor?.setBrushSize(value);
        syncMaskUi();
      } else if (action === "edgeGrow") {
        const clamped = clampEdgeParams(value, entry.edgeFeather ?? 1);
        entry.edgeGrow = clamped.grow;
        editor?.setEdgeParams(clamped.grow, entry.edgeFeather ?? 1);
        syncSources();
      } else if (action === "edgeFeather") {
        const clamped = clampEdgeParams(entry.edgeGrow ?? 0, value);
        entry.edgeFeather = clamped.feather;
        editor?.setEdgeParams(entry.edgeGrow ?? 0, clamped.feather);
        syncSources();
      } else if (action === "defocusStrength") {
        const clamped = clampDefocusStrength(value);
        entry.defocusStrength = clamped;
        editor?.setDefocusStrength(clamped);
        if (editor && editor.view !== "defocus") {
          editor.setView("defocus");
          syncMaskUi();
        }
        syncSources();
      } else if (action === "refineBiRefNet") {
        void refineWithBiRefNet();
      } else if (action === "exportFocus") {
        void exportFocusImage();
      } else if (action === "inpaintBg") {
        entry.inpaintBg = Boolean(value);
        syncSources();
      } else if (action === "undo") {
        editor?.undo();
      } else if (action === "reset") {
        samReqIdRef.current += 1;
        setSamBusy(false);
        clearSamInstanceState();
        entry.edgeGrow = 0;
        entry.edgeFeather = 1;
        entry.defocusStrength = 0.5;
        editor?.setEdgeParams(0, 1);
        editor?.setDefocusStrength(0.5);
        editor?.reset();
        syncSources();
      } else if (action === "switchFull") {
        void reconstructEntry("full");
      } else if (action === "reconstruct") {
        void reconstructEntry("layered");
      }
    },
    [
      announce,
      applySelectedInstances,
      clearSamInstanceState,
      exportFocusImage,
      reconstructEntry,
      refineWithBiRefNet,
      samInstances,
      syncMaskUi,
      syncSources,
    ],
  );

  const queueVisibilityPersist = useCallback(
    (updates) => {
      if (!updates || typeof updates !== "object") return;
      const keys = Object.keys(updates);
      if (keys.length === 0 || !serverRef.current.ready) return;
      Object.assign(visPendingRef.current, updates);
      if (visTimerRef.current) clearTimeout(visTimerRef.current);
      visTimerRef.current = setTimeout(() => {
        const ref = resolveCurrentSceneRef();
        const batch = visPendingRef.current;
        visPendingRef.current = {};
        visTimerRef.current = null;
        if (!ref || Object.keys(batch).length === 0) return;
        void patchPropsVisibility(ref, batch).catch(() => {
          // Non-fatal in static/read-only sessions.
        });
      }, 250);
    },
    [resolveCurrentSceneRef],
  );

  // Hybrid engine actions
  const hybridActions = useMemo(
    () => ({
      setViewMode: (mode) => {
        setHybridState((prev) => ({ ...prev, viewMode: mode }));
        hybridEngineRef.current?.setViewMode(mode);
      },
      setShading: (shading) => {
        setHybridState((prev) => ({ ...prev, shading }));
        hybridEngineRef.current?.setShading(shading);
      },
      setWireframe: (enabled) => {
        setHybridState((prev) => ({ ...prev, wireframe: Boolean(enabled) }));
        hybridEngineRef.current?.setWireframe(Boolean(enabled));
      },
      setBrightness: (value) => {
        setHybridState((prev) => ({ ...prev, brightness: value }));
        hybridEngineRef.current?.setBrightness(value);
      },
      selectObject: (id) => {
        setHybridState((prev) => ({ ...prev, selectedObjectId: id }));
        hybridEngineRef.current?.selectObject(id);
      },
      setObjectDisplay: (id, mode) => {
        const updates = hybridEngineRef.current?.setObjectDisplay(id, mode);
        queueVisibilityPersist(updates);
      },
      setPromptGroupDisplay: (promptKey, mode) => {
        const updates = hybridEngineRef.current?.setPromptGroupDisplay(
          promptKey,
          mode,
        );
        queueVisibilityPersist(updates);
      },
      setAllObjectsDisplay: (mode) => {
        const updates = hybridEngineRef.current?.setAllObjectsDisplay(mode);
        queueVisibilityPersist(updates);
      },
      setObjectLength: (id, factor) => {
        hybridEngineRef.current?.setObjectLength(id, factor);
      },
      resetAllLengths: () => {
        hybridEngineRef.current?.resetAllLengths();
      },
      focusObject: (id) => {
        hybridEngineRef.current?.focusObject(id);
      },
      setCameraPreset: (preset) => {
        hybridEngineRef.current?.setCameraPreset(preset);
      },
      setEffects: (fx) => {
        const normalized = {
          ...fx,
          camera_motion: normalizeCameraMotion(
            fx?.camera_motion || DEFAULT_CAMERA_MOTION,
          ),
        };
        hybridEffectsRef.current = normalized;
        setHybridState((prev) => ({ ...prev, effects: normalized }));
        hybridEngineRef.current?.applyEffects(normalized);
        hybridEngineRef.current?.setCameraPathOverlay(
          normalized.camera_motion,
          videoExportRef.current.showPathOverlay,
        );
      },
      loadSceneEffects: async () => {
        const ref = resolveCurrentSceneRef();
        if (!ref) return;
        try {
          const data = await fetchSceneEffects(ref);
          const aiOk = Boolean(data.ai_water_flow_available);
          const normalized = {
            ...data,
            camera_motion: normalizeCameraMotion(
              data?.camera_motion || DEFAULT_CAMERA_MOTION,
            ),
          };
          hybridEffectsRef.current = normalized;
          setHybridState((prev) => ({
            ...prev,
            effects: normalized,
            aiWaterFlowAvailable: aiOk,
          }));
          if (Number.isFinite(Number(normalized.loop_duration_s))) {
            setVideoExport((prev) => ({
              ...prev,
              durationSec: Math.max(
                4,
                Math.min(12, Math.round(Number(normalized.loop_duration_s))),
              ),
            }));
          }
          hybridEngineRef.current?.applyEffects(normalized);
          hybridEngineRef.current?.setCameraPathOverlay(
            normalized.camera_motion,
            videoExportRef.current.showPathOverlay,
          );
        } catch {
          // Optional effects endpoint absent or scene has no hybrid dir yet.
        }
      },
      saveEffects: async () => {
        const ref = resolveCurrentSceneRef();
        const fx = hybridEffectsRef.current;
        if (!ref || !fx) return;
        setHybridState((prev) => ({ ...prev, effectsBusyTask: "save" }));
        try {
          const saved = await saveSceneEffects(ref, fx);
          setHybridState((prev) => ({
            ...prev,
            effects: { ...saved, ai_water_flow_available: prev.aiWaterFlowAvailable },
            status: "Effects saved to effects.json",
            statusError: false,
          }));
        } catch (err) {
          setHybridState((prev) => ({
            ...prev,
            status: `Save failed: ${err.message}`,
            statusError: true,
          }));
        } finally {
          setHybridState((prev) => ({ ...prev, effectsBusyTask: null }));
        }
      },
      runAutoLights: async () => {
        const ref = resolveCurrentSceneRef();
        if (!ref) return;
        setHybridState((prev) => ({
          ...prev,
          effectsBusyTask: "lights",
          status: "Detecting 3D light emitters (SAM 3)…",
          statusError: false,
        }));
        try {
          const fx = await triggerAutoLights(ref);
          hybridEffectsRef.current = fx;
          setHybridState((prev) => ({
            ...prev,
            effects: fx,
            status: `Detected ${fx.lights?.length ?? 0} light emitter(s)`,
            statusError: false,
          }));
          hybridEngineRef.current?.applyEffects(fx);
        } catch (err) {
          setHybridState((prev) => ({
            ...prev,
            status: `Light detect failed: ${err.message}`,
            statusError: true,
          }));
        } finally {
          setHybridState((prev) => ({ ...prev, effectsBusyTask: null }));
        }
      },
      runExtractProps: async (optsOrPrompt, legacyHeroes) => {
        const ref = resolveCurrentSceneRef();
        if (!ref) return;
        const isObj = optsOrPrompt && typeof optsOrPrompt === "object";
        const payload = isObj
          ? {
              prompts: optsOrPrompt.prompts,
              mode: optsOrPrompt.mode || "unique",
              heroes: optsOrPrompt.heroes ?? 2,
              max_per_prompt: optsOrPrompt.maxPerPrompt ?? 8,
              cutout_inpaint: Boolean(optsOrPrompt.cutoutInpaint),
            }
          : {
              prompt: optsOrPrompt,
              mode: "instanced",
              heroes: legacyHeroes ?? 2,
            };
        const label = Array.isArray(payload.prompts)
          ? payload.prompts.join(", ")
          : String(payload.prompt || "props");
        setHybridState((prev) => ({
          ...prev,
          effectsBusyTask: "props",
          status: `Transforming ${label} to 3D (${payload.mode})…`,
          statusError: false,
        }));
        try {
          const res = await triggerExtractProps(ref, payload);
          const cutNote = res.cutout
            ? ` · cut ${res.cutout.removed_splats?.toLocaleString() ?? 0} splats`
            : "";
          if (res.effects) {
            hybridEffectsRef.current = res.effects;
            setHybridState((prev) => ({
              ...prev,
              effects: res.effects,
              status: `Added ${res.count} 3D item(s)${cutNote}`,
              statusError: false,
            }));
          } else {
            setHybridState((prev) => ({
              ...prev,
              status: `Added ${res.count} 3D item(s)${cutNote}`,
              statusError: false,
            }));
          }
          const hUrl =
            sourcesRef.current.get(selectedIdRef.current)?.standaloneHybridUrl ||
            resolveHybridSceneUrl(
              sourcesRef.current.get(selectedIdRef.current)?.result?.scene,
            );
          if (hUrl) void hybridEngineRef.current?.loadScene(hUrl);
        } catch (err) {
          setHybridState((prev) => ({
            ...prev,
            status: `Prop extraction failed: ${err.message}`,
            statusError: true,
          }));
        } finally {
          setHybridState((prev) => ({ ...prev, effectsBusyTask: null }));
        }
      },
      removePromptGroup: async (promptKey) => {
        const ref = resolveCurrentSceneRef();
        if (!ref) return;
        setHybridState((prev) => ({
          ...prev,
          effectsBusyTask: "props",
          status: `Removing "${promptKey}" items…`,
          statusError: false,
        }));
        try {
          const res = await removeSceneProps(ref, { prompt: promptKey });
          if (res.effects) {
            hybridEffectsRef.current = res.effects;
            setHybridState((prev) => ({
              ...prev,
              effects: res.effects,
              status: `Removed ${res.removed_count ?? 0} "${promptKey}" item(s)`,
              statusError: false,
            }));
          }
          const hUrl =
            sourcesRef.current.get(selectedIdRef.current)?.standaloneHybridUrl ||
            resolveHybridSceneUrl(
              sourcesRef.current.get(selectedIdRef.current)?.result?.scene,
            );
          if (hUrl) void hybridEngineRef.current?.loadScene(hUrl);
        } catch (err) {
          setHybridState((prev) => ({
            ...prev,
            status: `Remove failed: ${err.message}`,
            statusError: true,
          }));
        } finally {
          setHybridState((prev) => ({ ...prev, effectsBusyTask: null }));
        }
      },
      runCutoutInpaintProps: async () => {
        const ref = resolveCurrentSceneRef();
        if (!ref) return;
        setHybridState((prev) => ({
          ...prev,
          effectsBusyTask: "cutout",
          status: "Cutting out active 3D items & inpainting street (LaMa + MoGe-3)…",
          statusError: false,
        }));
        try {
          const res = await triggerCutoutInpaintProps(ref, {});
          setHybridState((prev) => ({
            ...prev,
            status: `Cut out ${res.cutout_ids?.length ?? 0} item(s) · -${(res.removed_splats ?? 0).toLocaleString()} / +${(res.added_splats ?? 0).toLocaleString()} splats`,
            statusError: false,
          }));
          const hUrl =
            sourcesRef.current.get(selectedIdRef.current)?.standaloneHybridUrl ||
            resolveHybridSceneUrl(
              sourcesRef.current.get(selectedIdRef.current)?.result?.scene,
            );
          if (hUrl) void hybridEngineRef.current?.loadScene(hUrl);
        } catch (err) {
          setHybridState((prev) => ({
            ...prev,
            status: `Cutout & inpaint failed: ${err.message}`,
            statusError: true,
          }));
        } finally {
          setHybridState((prev) => ({ ...prev, effectsBusyTask: null }));
        }
      },
      runRestoreStreet: async () => {
        const ref = resolveCurrentSceneRef();
        if (!ref) return;
        setHybridState((prev) => ({
          ...prev,
          effectsBusyTask: "restore",
          status: "Restoring original street splat cloud…",
          statusError: false,
        }));
        try {
          const res = await triggerRestoreStreet(ref);
          setHybridState((prev) => ({
            ...prev,
            status: `Restored street (${(res.total_street_splats ?? 0).toLocaleString()} splats)`,
            statusError: false,
          }));
          const hUrl =
            sourcesRef.current.get(selectedIdRef.current)?.standaloneHybridUrl ||
            resolveHybridSceneUrl(
              sourcesRef.current.get(selectedIdRef.current)?.result?.scene,
            );
          if (hUrl) void hybridEngineRef.current?.loadScene(hUrl);
        } catch (err) {
          setHybridState((prev) => ({
            ...prev,
            status: `Restore failed: ${err.message}`,
            statusError: true,
          }));
        } finally {
          setHybridState((prev) => ({ ...prev, effectsBusyTask: null }));
        }
      },
      runAutoWater: async () => {
        const ref = resolveCurrentSceneRef();
        if (!ref) return;
        setHybridState((prev) => ({
          ...prev,
          effectsBusyTask: "water",
          status: "Detecting water mask & slope flow map (SAM 3)…",
          statusError: false,
        }));
        try {
          const fx = await triggerAutoWater(ref);
          const next = {
            ...fx,
            water: { ...(fx.water || {}), _rev: Date.now() },
          };
          hybridEffectsRef.current = next;
          setHybridState((prev) => ({
            ...prev,
            effects: next,
            status: next.water?.enabled
              ? `Water ready (${next.water.preset})`
              : "No water detected",
            statusError: false,
          }));
          hybridEngineRef.current?.applyEffects(next);
        } catch (err) {
          setHybridState((prev) => ({
            ...prev,
            status: `Water detect failed: ${err.message}`,
            statusError: true,
          }));
        } finally {
          setHybridState((prev) => ({ ...prev, effectsBusyTask: null }));
        }
      },
      runAiWaterFlow: async () => {
        const ref = resolveCurrentSceneRef();
        if (!ref) return;
        setHybridState((prev) => ({
          ...prev,
          effectsBusyTask: "ai_flow",
          status: "Running LTX-Video + RAFT optical flow…",
          statusError: false,
        }));
        try {
          const fx = await triggerAiWaterFlow(ref);
          const next = {
            ...fx,
            water: { ...(fx.water || {}), _rev: Date.now() },
          };
          hybridEffectsRef.current = next;
          setHybridState((prev) => ({
            ...prev,
            effects: next,
            status: "AI flow map extracted (LTX-Video + RAFT)",
            statusError: false,
          }));
          hybridEngineRef.current?.applyEffects(next);
        } catch (err) {
          setHybridState((prev) => ({
            ...prev,
            status: `AI flow failed: ${err.message}`,
            statusError: true,
          }));
        } finally {
          setHybridState((prev) => ({ ...prev, effectsBusyTask: null }));
        }
      },
      saveFlowMap: async (pngBlob) => {
        const ref = resolveCurrentSceneRef();
        if (!ref) return;
        await uploadFlowMapPng(ref, pngBlob);
        const cur = hybridEffectsRef.current || {};
        const next = {
          ...cur,
          water: {
            ...(cur.water || {}),
            enabled: true,
            flow_map_file: "flow_map.png",
            flow_source: "manual_brush",
            _rev: Date.now(),
          },
        };
        hybridEffectsRef.current = next;
        setHybridState((prev) => ({ ...prev, effects: next }));
        hybridEngineRef.current?.applyEffects(next);
      },
      togglePlay: () => {
        setHybridState((prev) => {
          const next = !prev.effectsPlaying;
          hybridEngineRef.current?.setPlaying(next);
          return { ...prev, effectsPlaying: next };
        });
      },
      togglePlaceLight: () => {
        setHybridState((prev) => {
          const next = !prev.placingLight;
          hybridEngineRef.current?.setPlaceLightMode(next);
          return { ...prev, placingLight: next };
        });
      },
      setPlaceLightKind: (kind) => {
        placeLightKindRef.current = kind;
        setHybridState((prev) => ({ ...prev, placeLightKind: kind }));
      },
      selectLight: (id) => {
        setHybridState((prev) => ({ ...prev, selectedLightId: id }));
        hybridEngineRef.current?.setSelectedLightId(id);
      },
      placeLightAtCv: (posCv) => {
        const cur = hybridEffectsRef.current || {
          schema_version: 1,
          loop_duration_s: 4.0,
          wind_sway: 1.0,
          wind_object_types: null,
          light_boost: 1.0,
          ray_speed: 1.0,
          lights: [],
          water: {},
          mist: {},
        };
        const kind = placeLightKindRef.current || "headlight";
        const presetsByKind = {
          headlight: {
            preset: "headlight_flare",
            color_rgb: [1.0, 0.96, 0.86],
            radius_m: 1.0,
            intensity: 1.3,
            amplitude: 0.32,
            speed: 2.0,
            halo_size: 3.2,
            cone: true,
            cone_length_m: 11.0,
            cone_angle_rad: 0.42,
            cone_yaw_deg: 0,
            cone_pitch_deg: 0,
            ray_intensity: 1.25,
            ray_speed: 1.0,
          },
          lantern: {
            preset: "lantern_flicker",
            color_rgb: [1.0, 0.42, 0.16],
            radius_m: 1.0,
            intensity: 1.3,
            amplitude: 0.38,
            speed: 2.0,
            halo_size: 3.0,
            cone: false,
            cone_length_m: 6.0,
            cone_angle_rad: 0.35,
            cone_yaw_deg: 0,
            cone_pitch_deg: 0,
            ray_intensity: 1.0,
            ray_speed: 1.0,
          },
          taillight: {
            preset: "taillight_glow",
            color_rgb: [1.0, 0.14, 0.1],
            radius_m: 0.8,
            intensity: 1.25,
            amplitude: 0.28,
            speed: 1.0,
            halo_size: 2.6,
            cone: false,
            cone_length_m: 6.0,
            cone_angle_rad: 0.35,
            cone_yaw_deg: 0,
            cone_pitch_deg: 0,
            ray_intensity: 1.0,
            ray_speed: 1.0,
          },
          streetlight: {
            preset: "streetlight_shimmer",
            color_rgb: [1.0, 0.88, 0.65],
            radius_m: 1.2,
            intensity: 1.25,
            amplitude: 0.22,
            speed: 1.0,
            halo_size: 3.4,
            cone: true,
            cone_length_m: 10.0,
            cone_angle_rad: 0.45,
            cone_yaw_deg: 0,
            cone_pitch_deg: 0,
            ray_intensity: 1.0,
            ray_speed: 1.0,
          },
          traffic_light: {
            preset: "traffic_blink",
            color_rgb: [0.2, 1.0, 0.35],
            radius_m: 0.8,
            intensity: 1.3,
            amplitude: 0.45,
            speed: 1.0,
            halo_size: 2.4,
            cone: false,
            cone_length_m: 6.0,
            cone_angle_rad: 0.35,
            cone_yaw_deg: 0,
            cone_pitch_deg: 0,
            ray_intensity: 1.0,
            ray_speed: 1.0,
          },
        };
        const cfg = presetsByKind[kind] || presetsByKind.headlight;
        const id = `${kind}_${Date.now().toString(36).slice(-4)}`;
        const newLight = {
          id,
          kind,
          position_cv: posCv,
          phase: 0,
          enabled: true,
          source_label: "manual",
          ...cfg,
        };
        const next = { ...cur, lights: [...(cur.lights || []), newLight] };
        hybridEffectsRef.current = next;
        hybridEngineRef.current?.setPlaceLightMode(false);
        hybridEngineRef.current?.applyEffects(next);
        hybridEngineRef.current?.setSelectedLightId(id);
        setHybridState((prev) => ({
          ...prev,
          effects: next,
          placingLight: false,
          selectedLightId: id,
          status: `Placed light ${id}`,
        }));
      },
      setFlowBrushOpen: (open) => {
        setHybridState((prev) => ({ ...prev, flowBrushOpen: Boolean(open) }));
      },
      setCameraMotion: (patch) => {
        const cur = hybridEffectsRef.current || {
          schema_version: 1,
          loop_duration_s: videoExportRef.current.durationSec || 6.0,
          wind_sway: 1.0,
          wind_object_types: null,
          ray_speed: 1.0,
          lights: [],
          water: {},
          mist: {},
          camera_motion: DEFAULT_CAMERA_MOTION,
        };
        const nextMotion = normalizeCameraMotion({
          ...(cur.camera_motion || DEFAULT_CAMERA_MOTION),
          ...patch,
        });
        const next = { ...cur, camera_motion: nextMotion };
        hybridEffectsRef.current = next;
        setHybridState((prev) => ({ ...prev, effects: next }));
        hybridEngineRef.current?.setCameraPathOverlay(
          nextMotion,
          videoExportRef.current.showPathOverlay,
        );
        if (videoExportRef.current.previewingCamera) {
          hybridEngineRef.current?.setCameraPreview(
            nextMotion,
            true,
            videoExportRef.current.durationSec,
          );
        }
      },
      insertHomeCameraKeyframe: () => {
        const engine = hybridEngineRef.current;
        if (!engine) return;
        const pose = engine.getHomeCameraPose();
        const cur = hybridEffectsRef.current || {
          schema_version: 1,
          loop_duration_s: videoExportRef.current.durationSec || 6.0,
          wind_sway: 1.0,
          lights: [],
          water: {},
          mist: {},
          camera_motion: DEFAULT_CAMERA_MOTION,
        };
        const prevMotion = normalizeCameraMotion(cur.camera_motion);
        const kf = {
          id: `kf_home_${Date.now().toString(36).slice(-4)}`,
          position: pose.position,
          target: pose.target,
          fov: pose.fov,
        };
        const nextMotion = {
          ...prevMotion,
          mode: "custom_path",
          keyframes: [kf, ...prevMotion.keyframes],
        };
        const next = { ...cur, camera_motion: nextMotion };
        hybridEffectsRef.current = next;
        setHybridState((prev) => ({
          ...prev,
          effects: next,
          status: "Inserted Home view as keyframe #1",
          statusError: false,
        }));
        engine.setCameraPathOverlay(
          nextMotion,
          videoExportRef.current.showPathOverlay,
        );
        if (videoExportRef.current.previewingCamera) {
          engine.setCameraPreview(
            nextMotion,
            true,
            videoExportRef.current.durationSec,
          );
        }
      },
      addCameraKeyframe: () => {
        const engine = hybridEngineRef.current;
        if (!engine) return;
        const pose = engine.getCameraPose();
        const cur = hybridEffectsRef.current || {
          schema_version: 1,
          loop_duration_s: videoExportRef.current.durationSec || 6.0,
          wind_sway: 1.0,
          wind_object_types: null,
          ray_speed: 1.0,
          lights: [],
          water: {},
          mist: {},
          camera_motion: DEFAULT_CAMERA_MOTION,
        };
        const prevMotion = normalizeCameraMotion(cur.camera_motion);
        const id = `kf_${Date.now().toString(36).slice(-4)}`;
        const kf = {
          id,
          position: pose.position,
          target: pose.target,
          fov: pose.fov,
        };
        const nextMotion = {
          ...prevMotion,
          mode: "custom_path",
          keyframes: [...prevMotion.keyframes, kf],
        };
        const next = { ...cur, camera_motion: nextMotion };
        hybridEffectsRef.current = next;
        setHybridState((prev) => ({
          ...prev,
          effects: next,
          status: `Added keyframe #${nextMotion.keyframes.length}`,
          statusError: false,
        }));
        engine.setCameraPathOverlay(
          nextMotion,
          videoExportRef.current.showPathOverlay,
        );
        if (videoExportRef.current.previewingCamera) {
          engine.setCameraPreview(
            nextMotion,
            true,
            videoExportRef.current.durationSec,
          );
        }
      },
      updateCameraKeyframe: (id) => {
        const engine = hybridEngineRef.current;
        const cur = hybridEffectsRef.current;
        if (!engine || !cur) return;
        const pose = engine.getCameraPose();
        const prevMotion = normalizeCameraMotion(cur.camera_motion);
        const nextMotion = {
          ...prevMotion,
          keyframes: prevMotion.keyframes.map((kf) =>
            kf.id === id
              ? { ...kf, position: pose.position, target: pose.target, fov: pose.fov }
              : kf,
          ),
        };
        const next = { ...cur, camera_motion: nextMotion };
        hybridEffectsRef.current = next;
        setHybridState((prev) => ({ ...prev, effects: next }));
        engine.setCameraPathOverlay(
          nextMotion,
          videoExportRef.current.showPathOverlay,
        );
        if (videoExportRef.current.previewingCamera) {
          engine.setCameraPreview(
            nextMotion,
            true,
            videoExportRef.current.durationSec,
          );
        }
      },
      jumpToCameraKeyframe: (id) => {
        const cur = hybridEffectsRef.current;
        if (!cur) return;
        const kf = normalizeCameraMotion(cur.camera_motion).keyframes.find(
          (k) => k.id === id,
        );
        if (kf) hybridEngineRef.current?.jumpToKeyframe(kf);
      },
      deleteCameraKeyframe: (id) => {
        const cur = hybridEffectsRef.current;
        if (!cur) return;
        const prevMotion = normalizeCameraMotion(cur.camera_motion);
        const nextMotion = {
          ...prevMotion,
          keyframes: prevMotion.keyframes.filter((k) => k.id !== id),
        };
        const next = { ...cur, camera_motion: nextMotion };
        hybridEffectsRef.current = next;
        setHybridState((prev) => ({ ...prev, effects: next }));
        hybridEngineRef.current?.setCameraPathOverlay(
          nextMotion,
          videoExportRef.current.showPathOverlay,
        );
        if (videoExportRef.current.previewingCamera) {
          hybridEngineRef.current?.setCameraPreview(
            nextMotion,
            true,
            videoExportRef.current.durationSec,
          );
        }
      },
      moveCameraKeyframe: (id, delta) => {
        const cur = hybridEffectsRef.current;
        if (!cur) return;
        const prevMotion = normalizeCameraMotion(cur.camera_motion);
        const kfs = [...prevMotion.keyframes];
        const idx = kfs.findIndex((k) => k.id === id);
        const target = idx + delta;
        if (idx < 0 || target < 0 || target >= kfs.length) return;
        const [item] = kfs.splice(idx, 1);
        kfs.splice(target, 0, item);
        const nextMotion = { ...prevMotion, keyframes: kfs };
        const next = { ...cur, camera_motion: nextMotion };
        hybridEffectsRef.current = next;
        setHybridState((prev) => ({ ...prev, effects: next }));
        hybridEngineRef.current?.setCameraPathOverlay(
          nextMotion,
          videoExportRef.current.showPathOverlay,
        );
        if (videoExportRef.current.previewingCamera) {
          hybridEngineRef.current?.setCameraPreview(
            nextMotion,
            true,
            videoExportRef.current.durationSec,
          );
        }
      },
      clearCameraKeyframes: () => {
        const cur = hybridEffectsRef.current;
        if (!cur) return;
        const prevMotion = normalizeCameraMotion(cur.camera_motion);
        const nextMotion = { ...prevMotion, keyframes: [] };
        const next = { ...cur, camera_motion: nextMotion };
        hybridEffectsRef.current = next;
        setHybridState((prev) => ({ ...prev, effects: next }));
        hybridEngineRef.current?.setCameraPathOverlay(nextMotion, false);
        if (videoExportRef.current.previewingCamera) {
          hybridEngineRef.current?.setCameraPreview(
            nextMotion,
            true,
            videoExportRef.current.durationSec,
          );
        }
      },
      toggleCameraPreview: () => {
        const motion = normalizeCameraMotion(
          hybridEffectsRef.current?.camera_motion || DEFAULT_CAMERA_MOTION,
        );
        setVideoExport((prev) => {
          const next = !prev.previewingCamera;
          hybridEngineRef.current?.setCameraPreview(
            motion,
            next,
            videoExportRef.current.durationSec,
          );
          if (next) {
            setHybridState((h) => ({ ...h, effectsPlaying: true }));
          }
          return { ...prev, previewingCamera: next };
        });
      },
      setShowPathOverlay: (visible) => {
        const show = Boolean(visible);
        setVideoExport((prev) => ({ ...prev, showPathOverlay: show }));
        const motion = normalizeCameraMotion(
          hybridEffectsRef.current?.camera_motion || DEFAULT_CAMERA_MOTION,
        );
        hybridEngineRef.current?.setCameraPathOverlay(motion, show);
      },
      exportHybridLoopMp4: () => {
        void downloadVideo();
      },
      exportToBlender: async (requestedAction = "auto") => {
        const ref = resolveCurrentSceneRef();
        if (!ref) {
          setHybridState((prev) => ({
            ...prev,
            status:
              "Standalone mode: run `uv run --no-sync python -m splat_studio.scene_objects.blender_export <hybrid_dir>`",
            statusError: false,
          }));
          return;
        }
        const action =
          requestedAction === "auto"
            ? serverRef.current.blender_available
              ? "launch"
              : "script"
            : requestedAction;
        const shading = hybridEngineRef.current?.state?.shading || "unlit";
        const triggerDownload = (url, filename) => {
          const link = document.createElement("a");
          link.href = url;
          link.download = filename;
          document.body.appendChild(link);
          link.click();
          link.remove();
        };
        setHybridState((prev) => ({
          ...prev,
          effectsBusyTask: "blender",
          status:
            action === "launch"
              ? "Opening hybrid scene in Blender…"
              : action === "build_blend"
                ? "Building hybrid_scene.blend in Blender…"
                : action === "glb"
                  ? "Exporting combined hybrid_meshes.glb…"
                  : "Generating open_in_blender.py…",
          statusError: false,
        }));
        try {
          await exportSceneToBlender(ref, { action, shading });
          if (action === "launch") {
            setHybridState((prev) => ({
              ...prev,
              status: "Opened hybrid scene in Blender",
              statusError: false,
            }));
          } else if (action === "script") {
            triggerDownload(getBlenderScriptUrl(ref), "open_in_blender.py");
            setHybridState((prev) => ({
              ...prev,
              status:
                "Downloaded open_in_blender.py — run in Blender or set SPLAT_BLENDER_BIN",
              statusError: false,
            }));
          } else if (action === "build_blend") {
            triggerDownload(getBlenderBlendUrl(ref), "hybrid_scene.blend");
            setHybridState((prev) => ({
              ...prev,
              status: "Built & downloaded hybrid_scene.blend",
              statusError: false,
            }));
          } else if (action === "glb") {
            triggerDownload(getBlenderGlbUrl(ref), "hybrid_meshes.glb");
            setHybridState((prev) => ({
              ...prev,
              status: "Exported combined hybrid_meshes.glb",
              statusError: false,
            }));
          }
        } catch (err) {
          setHybridState((prev) => ({
            ...prev,
            status: `Blender export failed: ${err.message}`,
            statusError: true,
          }));
        } finally {
          setHybridState((prev) => ({ ...prev, effectsBusyTask: null }));
        }
      },
    }),
    [downloadVideo, queueVisibilityPersist, resolveCurrentSceneRef],
  );

  // Switching between Photo / Mask / 3D Splat / Hybrid 3D tabs
  const switchViewTab = useCallback(
    (next) => {
      const entry = sourcesRef.current.get(selectedIdRef.current);
      if (!entry) return;
      if (next === "photo" && entry.url && entry.kind !== "splat") {
        setViewTab("photo");
      } else if (next === "mask" && entry.phase === "awaiting_mask") {
        setViewTab("mask");
      } else if (next === "scene" && entry.result) {
        setViewTab("scene");
        requestAnimationFrame(() => viewerRef.current?.invalidate());
      } else if (
        next === "hybrid" &&
        (entry.standaloneHybridUrl || resolveHybridSceneUrl(entry.result?.scene))
      ) {
        setViewTab("hybrid");
      }
      if (next !== "scene") stopMotion();
    },
    [stopMotion],
  );

  // Initial startup: check backend status, autosaves, and deep links
  useEffect(() => {
    let cancelled = false;
    async function boot() {
      if (isStandaloneHybrid) {
        try {
          const data = await fetchStatus();
          if (cancelled) return;
          setServer({ ...data, checked: true, standalone: false });
          void refreshAutosaves();
        } catch {
          if (cancelled) return;
          // Static serve.py has no /api/status route — keep standalone quiet.
          setServer((prev) => ({
            ...prev,
            checked: true,
            ready: false,
            standalone: true,
          }));
        }
        return;
      }
      try {
        const data = await fetchStatus();
        if (cancelled) return;
        setServer({ ...data, checked: true, standalone: false });
        if (!data.ready && data.detail) announce(data.detail, true);
        await refreshAutosaves();
        const deepAutosave = new URLSearchParams(window.location.search).get(
          "autosave",
        );
        if (deepAutosave && !cancelled) {
          void loadAutosaveFolder(deepAutosave);
        }
      } catch {
        if (cancelled) return;
        setServer((prev) => ({
          ...prev,
          checked: true,
          ready: false,
          detail: "Unable to reach the server. Reload the page to retry.",
        }));
        announce("Unable to reach the server. Reload the page to retry.", true);
      }
    }
    void boot();
    return () => {
      cancelled = true;
    };
  }, [announce, isStandaloneHybrid, loadAutosaveFolder, refreshAutosaves]);

  const currentSource = useMemo(
    () =>
      sourceList.find((s) => s.id === selectedId) ?? sourceList[0] ?? null,
    [sourceList, selectedId],
  );

  // Workflow ticker when a job stage is active
  const workflowCurrent = currentSource?.workflow?.current ?? null;
  useEffect(() => {
    if (!workflowCurrent) return;
    const id = setInterval(() => setWorkflowTick((n) => n + 1), 100);
    return () => clearInterval(id);
  }, [workflowCurrent]);

  // Derived workflow stages array for TelemetryBar
  const workflowSummary = useMemo(() => {
    void workflowTick;
    const mode =
      currentSource?.phase === "awaiting_mask" ||
      currentSource?.hasScene ||
      currentSource?.pending
        ? currentSource.mode
        : selectedMode;
    const names = stageNamesForMode(mode === "layered" ? "layered" : "full");
    const wf = currentSource?.workflow ?? EMPTY_WORKFLOW;
    const seconds = wf.seconds || {};
    let total = 0;
    let slowestName = null;
    let slowestVal = 0;
    const extra = workflowCurrent
      ? Math.max(0, (performance.now() - workflowReceivedAtRef.current) / 1000)
      : 0;
    const steps = names.map((name) => {
      const active = wf.current === name;
      const base = seconds[name];
      const val = active ? (base ?? 0) + extra : base;
      if (Number.isFinite(val)) {
        total += val;
        if (val > slowestVal) {
          slowestVal = val;
          slowestName = name;
        }
      }
      return {
        name,
        label: STAGE_LABELS[name] || name,
        active,
        value: Number.isFinite(val) ? val : null,
      };
    });
    return {
      mode,
      active: Boolean(wf.current),
      total: slowestName ? total : null,
      slowestName: !wf.current ? slowestName : null,
      slowestVal,
      steps: steps.map((s) => ({
        ...s,
        share: slowestVal > 0 && s.value !== null ? s.value / slowestVal : 0,
        isSlowest: !wf.current && s.name === slowestName,
      })),
    };
  }, [currentSource, selectedMode, workflowCurrent, workflowTick]);

  const effectiveReconMode =
    currentSource?.hasScene ||
    currentSource?.pending ||
    currentSource?.phase === "awaiting_mask"
      ? currentSource.mode ?? selectedMode
      : selectedMode;

  const reconLocked =
    Boolean(activeGenIdRef.current) ||
    Boolean(currentSource?.pending) ||
    currentSource?.phase === "awaiting_mask" ||
    Boolean(currentSource?.hasScene);

  return {
    dark,
    accent,
    toggleTheme,
    selectAccent,
    leftDockOpen,
    rightInspectorOpen,
    toggleLeftDock,
    toggleRightInspector,
    zenMode,
    setZenMode,
    toggleZenMode,
    telemetryExpanded,
    setTelemetryExpanded,
    shortcutsOpen,
    setShortcutsOpen,
    compareOpacity,
    setCompareOpacity,
    server,
    isStandaloneHybrid,
    autosaves,
    refreshAutosaves,
    loadAutosaveFolder,
    importAutosaveFiles,
    sourceList,
    currentSource,
    selectedId,
    selectSource,
    chooseFiles,
    removeSource,
    selectedMode,
    setSelectedMode,
    effectiveReconMode,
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
    reconstructEntry,
    viewTab,
    switchViewTab,
    notice,
    zoomState,
    zoomIn,
    zoomOut,
    zoomReset,
    motionAvailable,
    motionActive,
    toggleMotion,
    cameraMode: currentSource?.cameraMode || "framed",
    setCameraMode,
    resetView,
    photoAspect,
    setPhotoAspect,
    maskUi,
    maskAction,
    samBusy,
    birefBusy,
    samText,
    samInstances,
    selectedInstanceIds,
    runSamText,
    downloadPly,
    downloadVideo,
    cancelVideoExport,
    videoExport,
    setVideoExport,
    setVideoExportOption,
    splatCanvasRef,
    maskCanvasRef,
    viewerRef,
    hybridEngineRef,
    hybridState,
    setHybridState,
    hybridActions,
    workflowSummary,
    hasActiveGeneration: Boolean(activeGenIdRef.current),
  };
}
