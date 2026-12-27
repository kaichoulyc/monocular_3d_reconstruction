import * as THREE from "three";
import type { EarthDotsData } from "../data/earthDots";
import { FullCloudLruCache, loadGlp1, type Glp1Data } from "../data/glp1";
import { resolveManifestAssetUrl } from "../data/manifestLoader";
import type { Manifest, PhotoEntry, PlaceEntry } from "../types/manifest";
import type {
  AppLevel,
  DirectorHost,
  SceneEvalState,
  TransitionPhase,
} from "../types/state";
import { BeaconOverlay } from "../ui/BeaconOverlay";
import { ContainerOverlay } from "../ui/ContainerOverlay";
import { FullCloudHud } from "../ui/FullCloudHud";
import {
  CameraRig,
  DEFAULT_GLOBE_DISTANCE,
  MIN_GLOBE_DISTANCE,
} from "./CameraRig";
import { computeScreenClusters, type ClusterMarker } from "./Clustering";
import {
  ContainerLayer,
  computeAdaptiveGrid,
  type GridSlot,
} from "./ContainerLayer";
import { EarthLayer } from "./EarthLayer";
import { FullCloudLayer } from "./FullCloudLayer";
import { GLOBE_RADIUS, latLonToVec3, normalizeLonDeg } from "./geo";
import { GLOBE_THEME } from "./theme";

export const CONTAINER_OPEN_DURATION_SEC = 0.9;
export const CONTAINER_CLOSE_DURATION_SEC = 2.3;
export const CONTAINER_CLOSE_FADE_END_FRAC = 0.15;
export const HURRICANE_START_FRAC = 0.2;
export const CLOSE_CAMERA_PULLBACK_START_FRAC = 0.34;
export const FULL_OPEN_DURATION_SEC = 1.0;
export const FULL_CLOSE_DURATION_SEC = 0.9;
export const CONTAINER_EARTH_DIM = 0.35;
export const IMPACT_RIPPLE_MERGE_THRESHOLD = 0.92;

const FULL_CLOUD_CACHE_LIMIT = 3;
const CLUSTER_RADIUS_PX = 56;
const AUTO_SPIN_DEG_PER_SEC = 4.2;
const BLACK_COLOR = new THREE.Color("#000000");
const GLOBE_BG_COLOR = new THREE.Color(GLOBE_THEME.bgGlobeHex);

export interface TransitionSnapshot {
  level: AppLevel;
  phase: TransitionPhase;
  phaseProgress: number;
  activePlaceId: string | null;
  activePhotoId: string | null;
  earthVisible: boolean;
  earthFrozen: boolean;
  earthDimFactor: number;
  containerVisible: boolean;
  containerOpenProgress: number;
  containerOpacity: number;
  mergeProgress: number;
  dimOthersAmount: number;
  fullVisible: boolean;
  fullOpacity: number;
  collapseProgress: number;
  showBeacons: boolean;
  impactRippleFired: boolean;
}

export interface TransitionStepResult {
  snapshot: TransitionSnapshot;
  impactRipplePlaceId: string | null;
}

export function getFullCloudKey(photo: PhotoEntry): string {
  return photo.full_cloud;
}

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / Math.max(edge1 - edge0, 1e-6));
  return t * t * (3 - 2 * t);
}

function computeHurricaneMergeProgress(closeFrac: number): number {
  return clamp01(
    (closeFrac - HURRICANE_START_FRAC) / (1 - HURRICANE_START_FRAC),
  );
}

function lerpAngleDeg(from: number, to: number, alpha: number): number {
  const delta = normalizeLonDeg(to - from);
  return normalizeLonDeg(from + delta * alpha);
}

/**
 * Pure deterministic 3-level state machine governing:
 *   globe <-> opening_container -> container <-> opening_full -> full
 * and the closing orbital-merge ripple event at mergeProgress >= 0.92.
 */
export class TransitionController {
  private phase: TransitionPhase = "globe";
  private phaseElapsedSec = 0;
  private activePlaceId: string | null = null;
  private activePhotoId: string | null = null;
  private impactRippleFired = false;

  getPhase(): TransitionPhase {
    return this.phase;
  }

  openPlace(placeId: string): boolean {
    if (this.phase !== "globe") {
      return false;
    }
    this.phase = "opening_container";
    this.phaseElapsedSec = 0;
    this.activePlaceId = placeId;
    this.activePhotoId = null;
    this.impactRippleFired = false;
    return true;
  }

  openPhoto(photoId: string): boolean {
    if (this.phase !== "container" || this.activePlaceId === null) {
      return false;
    }
    this.phase = "opening_full";
    this.phaseElapsedSec = 0;
    this.activePhotoId = photoId;
    return true;
  }

  closeFull(): boolean {
    if (this.phase === "full") {
      this.phase = "closing_full";
      this.phaseElapsedSec = 0;
      return true;
    }
    if (this.phase === "opening_full") {
      const progress = clamp01(this.phaseElapsedSec / FULL_OPEN_DURATION_SEC);
      this.phase = "closing_full";
      this.phaseElapsedSec = (1 - progress) * FULL_CLOSE_DURATION_SEC;
      return true;
    }
    return false;
  }

  closeContainer(hasLoadedClouds = true): boolean {
    if (this.phase === "opening_container" && !hasLoadedClouds) {
      this.resetToGlobe();
      return true;
    }
    if (this.phase === "container" || this.phase === "opening_container") {
      this.phase = "closing_container";
      this.phaseElapsedSec = 0;
      this.impactRippleFired = false;
      return true;
    }
    return false;
  }

  resetToGlobe(): void {
    this.phase = "globe";
    this.phaseElapsedSec = 0;
    this.activePlaceId = null;
    this.activePhotoId = null;
    this.impactRippleFired = false;
  }

  step(dtSec: number): TransitionStepResult {
    let impactRipplePlaceId: string | null = null;
    if (dtSec > 0) {
      this.phaseElapsedSec += dtSec;
      impactRipplePlaceId = this.advancePhase();
    }
    return {
      snapshot: this.getSnapshot(),
      impactRipplePlaceId,
    };
  }

  getSnapshot(): TransitionSnapshot {
    const base: TransitionSnapshot = {
      level: "globe",
      phase: this.phase,
      phaseProgress: 1,
      activePlaceId: this.activePlaceId,
      activePhotoId: this.activePhotoId,
      earthVisible: true,
      earthFrozen: false,
      earthDimFactor: 0,
      containerVisible: false,
      containerOpenProgress: 0,
      containerOpacity: 0,
      mergeProgress: 0,
      dimOthersAmount: 0,
      fullVisible: false,
      fullOpacity: 0,
      collapseProgress: 0,
      showBeacons: false,
      impactRippleFired: this.impactRippleFired,
    };

    switch (this.phase) {
      case "globe":
        return { ...base, showBeacons: true };

      case "opening_container": {
        const t = clamp01(this.phaseElapsedSec / CONTAINER_OPEN_DURATION_SEC);
        const eased = smoothstep(0, 1, t);
        return {
          ...base,
          level: "container",
          phaseProgress: t,
          earthDimFactor: CONTAINER_EARTH_DIM * eased,
          containerVisible: true,
          containerOpenProgress: t,
          containerOpacity: eased,
        };
      }

      case "container":
        return {
          ...base,
          level: "container",
          earthFrozen: true,
          earthDimFactor: CONTAINER_EARTH_DIM,
          containerVisible: true,
          containerOpenProgress: 1,
          containerOpacity: 1,
        };

      case "closing_container": {
        const t = clamp01(this.phaseElapsedSec / CONTAINER_CLOSE_DURATION_SEC);
        return {
          ...base,
          level: "globe",
          phaseProgress: t,
          earthFrozen: false,
          earthDimFactor: CONTAINER_EARTH_DIM * (1 - smoothstep(0, 0.28, t)),
          containerVisible: true,
          containerOpenProgress: 1,
          containerOpacity: 1 - smoothstep(0, CONTAINER_CLOSE_FADE_END_FRAC, t),
          mergeProgress: computeHurricaneMergeProgress(t),
          showBeacons: false,
        };
      }

      case "opening_full": {
        const t = clamp01(this.phaseElapsedSec / FULL_OPEN_DURATION_SEC);
        return {
          ...base,
          level: "full",
          phaseProgress: t,
          earthFrozen: true,
          earthDimFactor: CONTAINER_EARTH_DIM,
          containerVisible: true,
          containerOpenProgress: 1,
          containerOpacity: 1 - smoothstep(0, 0.45, t),
          dimOthersAmount: smoothstep(0, 0.5, t),
          fullVisible: true,
          fullOpacity: smoothstep(0.15, 0.85, t),
          collapseProgress: 1 - t,
        };
      }

      case "full":
        return {
          ...base,
          level: "full",
          earthVisible: false,
          earthFrozen: true,
          earthDimFactor: CONTAINER_EARTH_DIM,
          containerVisible: false,
          fullVisible: true,
          fullOpacity: 1,
          collapseProgress: 0,
        };

      case "closing_full": {
        const t = clamp01(this.phaseElapsedSec / FULL_CLOSE_DURATION_SEC);
        return {
          ...base,
          level: "container",
          phaseProgress: t,
          earthFrozen: true,
          earthDimFactor: CONTAINER_EARTH_DIM,
          containerVisible: true,
          containerOpenProgress: 1,
          containerOpacity: smoothstep(0.45, 1, t),
          dimOthersAmount: 1 - smoothstep(0.25, 0.9, t),
          fullVisible: true,
          fullOpacity: 1 - smoothstep(0.55, 1, t),
          collapseProgress: t,
        };
      }
    }
  }

  private advancePhase(): string | null {
    switch (this.phase) {
      case "opening_container":
        if (this.phaseElapsedSec >= CONTAINER_OPEN_DURATION_SEC) {
          this.phase = "container";
          this.phaseElapsedSec = 0;
        }
        return null;

      case "closing_container": {
        const t = clamp01(this.phaseElapsedSec / CONTAINER_CLOSE_DURATION_SEC);
        const mergeProgress = computeHurricaneMergeProgress(t);
        let ripplePlaceId: string | null = null;
        if (
          mergeProgress >= IMPACT_RIPPLE_MERGE_THRESHOLD &&
          !this.impactRippleFired
        ) {
          this.impactRippleFired = true;
          ripplePlaceId = this.activePlaceId;
        }
        if (this.phaseElapsedSec >= CONTAINER_CLOSE_DURATION_SEC) {
          this.phase = "globe";
          this.phaseElapsedSec = 0;
          this.activePlaceId = null;
          this.activePhotoId = null;
          this.impactRippleFired = false;
        }
        return ripplePlaceId;
      }

      case "opening_full":
        if (this.phaseElapsedSec >= FULL_OPEN_DURATION_SEC) {
          this.phase = "full";
          this.phaseElapsedSec = 0;
        }
        return null;

      case "closing_full":
        if (this.phaseElapsedSec >= FULL_CLOSE_DURATION_SEC) {
          this.phase = "container";
          this.phaseElapsedSec = 0;
          this.activePhotoId = null;
        }
        return null;

      case "globe":
      case "container":
      case "full":
        return null;
    }
  }
}

interface GlobeTween {
  lat: number;
  lon: number;
  distance: number;
}

export class GlobeApp implements DirectorHost {
  private readonly container: HTMLElement;
  private readonly manifest: Manifest;
  private readonly placesById = new Map<string, PlaceEntry>();

  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly cameraRig: CameraRig;
  private readonly earthLayer: EarthLayer;
  private readonly containerLayer = new ContainerLayer();
  private readonly fullCloudLayer = new FullCloudLayer();
  private readonly transitions = new TransitionController();

  private readonly beaconOverlay: BeaconOverlay;
  private readonly containerOverlay: ContainerOverlay;
  private readonly fullCloudHud: FullCloudHud;
  private readonly chromeHeader: HTMLDivElement;
  private readonly globeHint: HTMLDivElement;

  private readonly miniCloudCache = new Map<string, Glp1Data[]>();
  private readonly miniCloudInflight = new Map<string, Promise<Glp1Data[]>>();
  private readonly fullCloudCache = new FullCloudLruCache<Glp1Data>(
    FULL_CLOUD_CACHE_LIMIT,
  );
  private readonly fullCloudInflight = new Map<string, Promise<Glp1Data>>();

  private readonly tmpPinLocal = new THREE.Vector3();
  private readonly tmpPinWorld = new THREE.Vector3();
  private readonly tmpCellCenter = new THREE.Vector3();
  private readonly tmpBgColor = new THREE.Color();
  private readonly tmpRendererSize = new THREE.Vector2();
  private readonly tmpAnchorCamera = new THREE.PerspectiveCamera();

  private rafId: number | null = null;
  private lastFrameMs = 0;
  private simTimeSec = 0;
  private earthTimeSec = 0;
  private nextAmbientRippleSec = 2.6;
  private viewportWidth = 1280;
  private viewportHeight = 720;

  private interactivePaused = false;
  private livingShiftEnabled = true;
  private globeTween: GlobeTween | null = null;
  private pendingCloseTween: GlobeTween | null = null;

  private loadedContainerPlaceId: string | null = null;
  private lastGridLayoutSignature = "";
  private containerLoading = false;
  private containerError: string | null = null;
  private activeSlots: GridSlot[] = [];

  private activePhotoIndex = 0;
  private loadedFullCloudKey: string | null = null;
  private fullLoading = false;
  private fullError: string | null = null;

  private directorMutatedScene = false;
  private directorRippleActivePrev = false;
  private directorLastTimeSec = -1;

  private readonly activePointers = new Map<number, { x: number; y: number }>();
  private isDragging = false;
  private dragButton = 0;
  private lastPinchDistance = 0;
  private lastInteractionTimeSec = -100;

  private readonly boundResize: () => void;
  private readonly boundKeyDown: (event: KeyboardEvent) => void;
  private readonly boundPointerDown: (event: PointerEvent) => void;
  private readonly boundPointerMove: (event: PointerEvent) => void;
  private readonly boundPointerUp: (event: PointerEvent) => void;
  private readonly boundWheel: (event: WheelEvent) => void;
  private readonly boundContextMenu: (event: MouseEvent) => void;
  private readonly boundDoubleClick: () => void;

  constructor(
    container: HTMLElement,
    manifest: Manifest,
    earthDots: EarthDotsData,
  ) {
    this.container = container;
    this.manifest = manifest;
    for (const place of manifest.places) {
      this.placesById.set(place.id, place);
    }

    const rect = container.getBoundingClientRect();
    this.viewportWidth = Math.max(1, Math.round(rect.width || window.innerWidth));
    this.viewportHeight = Math.max(1, Math.round(rect.height || window.innerHeight));

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: "high-performance",
      preserveDrawingBuffer: false,
    });
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(this.viewportWidth, this.viewportHeight, true);
    this.renderer.setClearColor(GLOBE_BG_COLOR, 1);
    this.renderer.domElement.className = "globe-canvas";
    this.container.appendChild(this.renderer.domElement);

    this.cameraRig = new CameraRig(this.viewportWidth / this.viewportHeight);
    this.cameraRig.setViewport(this.viewportWidth, this.viewportHeight);
    this.cameraRig.setGlobeTarget(
      manifest.default_view.lat,
      manifest.default_view.lon,
      manifest.default_view.distance || DEFAULT_GLOBE_DISTANCE,
    );

    this.earthLayer = new EarthLayer(
      earthDots,
      Math.min(window.devicePixelRatio || 1, 2),
    );
    this.earthLayer.setArcs(manifest.places, manifest.arcs);
    this.earthLayer.setRotation(
      manifest.default_view.lat,
      manifest.default_view.lon,
    );

    this.scene.add(this.earthLayer.group);
    this.scene.add(this.containerLayer.getBackdropObject());
    this.scene.add(this.containerLayer.getObject());
    this.scene.add(this.fullCloudLayer.getObject());

    this.chromeHeader = document.createElement("div");
    this.chromeHeader.className = "globe-brand";
    this.chromeHeader.innerHTML =
      '<span class="globe-brand-dot" aria-hidden="true"></span><span>POINT-CLOUD GLOBE</span>';
    this.container.appendChild(this.chromeHeader);

    this.globeHint = document.createElement("div");
    this.globeHint.className = "interaction-hint";
    this.globeHint.textContent =
      "Drag to orbit · Scroll to zoom · Click a pin or cluster";
    this.container.appendChild(this.globeHint);

    this.beaconOverlay = new BeaconOverlay(this.container, {
      onSelectCluster: (marker) => this.handleSelectCluster(marker),
      onSelectPlace: (place) => void this.handleSelectPlace(place),
    });

    this.containerOverlay = new ContainerOverlay(this.container, {
      onClose: () => this.handleCloseContainer(),
      onHoverPhoto: (index, _photo, localX, localY) => {
        this.containerLayer.setHoverIndex(index, localX, localY);
      },
      onSelectPhoto: (index, photo) => void this.handleSelectPhoto(index, photo),
    });

    this.fullCloudHud = new FullCloudHud(this.container, {
      onBack: () => this.handleCloseFull(),
      onResetView: () => this.cameraRig.resetToHome(),
      onToggleLivingShift: () => {
        this.livingShiftEnabled = !this.livingShiftEnabled;
      },
    });

    this.boundResize = () => this.handleResize();
    this.boundKeyDown = (event) => this.handleKeyDown(event);
    this.boundPointerDown = (event) => this.handlePointerDown(event);
    this.boundPointerMove = (event) => this.handlePointerMove(event);
    this.boundPointerUp = (event) => this.handlePointerUp(event);
    this.boundWheel = (event) => this.handleWheel(event);
    this.boundContextMenu = (event) => {
      if (this.transitions.getSnapshot().level === "full") {
        event.preventDefault();
      }
    };
    this.boundDoubleClick = () => {
      if (this.transitions.getSnapshot().level === "full") {
        this.cameraRig.resetToHome();
      }
    };

    const canvas = this.renderer.domElement;
    window.addEventListener("resize", this.boundResize);
    window.addEventListener("keydown", this.boundKeyDown);
    canvas.addEventListener("pointerdown", this.boundPointerDown);
    window.addEventListener("pointermove", this.boundPointerMove);
    window.addEventListener("pointerup", this.boundPointerUp);
    window.addEventListener("pointercancel", this.boundPointerUp);
    canvas.addEventListener("wheel", this.boundWheel, { passive: false });
    canvas.addEventListener("contextmenu", this.boundContextMenu);
    canvas.addEventListener("dblclick", this.boundDoubleClick);

    this.lastFrameMs = performance.now();
    this.startLoop();
  }

  getCanvas(): HTMLCanvasElement {
    return this.renderer.domElement;
  }

  getManifest(): Manifest {
    return this.manifest;
  }

  pauseInteractiveLoop(paused: boolean): void {
    this.interactivePaused = paused;
    if (!paused) {
      this.lastFrameMs = performance.now();
      this.directorRippleActivePrev = false;
    }
  }

  restoreInteractiveViewport(): void {
    this.pendingCloseTween = null;
    if (this.directorMutatedScene) {
      this.directorMutatedScene = false;
      this.transitions.resetToGlobe();
      this.loadedContainerPlaceId = null;
      this.loadedFullCloudKey = null;
      this.activePhotoIndex = 0;
      this.activeSlots = [];
      this.containerError = null;
      this.containerLoading = false;
      this.fullError = null;
      this.fullLoading = false;
      this.cameraRig.setActivePhoto(null);
      this.cameraRig.resetToHome();
      this.containerLayer.setVisible(false);
      this.fullCloudLayer.setVisible(false);
    }

    const rect = this.container.getBoundingClientRect();
    this.viewportWidth = Math.max(1, Math.round(rect.width || window.innerWidth));
    this.viewportHeight = Math.max(1, Math.round(rect.height || window.innerHeight));

    const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
    this.renderer.setPixelRatio(pixelRatio);
    this.renderer.setSize(this.viewportWidth, this.viewportHeight, true);
    this.renderer.setClearColor(GLOBE_BG_COLOR, 1);
    this.earthLayer.setPixelRatio(pixelRatio);
    this.cameraRig.setViewport(this.viewportWidth, this.viewportHeight);
    this.recomputeActiveGridLayout();
    this.renderInteractiveFrame(0);
  }

  async preloadPlaceForDirector(placeId: string, photoId: string): Promise<void> {
    const place = this.placesById.get(placeId);
    if (!place) {
      throw new Error(`Unknown place id for Director: ${placeId}`);
    }
    const photoIndex = place.photos.findIndex((p) => p.id === photoId);
    const resolvedIndex = photoIndex >= 0 ? photoIndex : 0;
    const photo = place.photos[resolvedIndex];
    if (!photo) {
      throw new Error(`Place ${placeId} contains no photos.`);
    }

    const [miniClouds, fullCloud] = await Promise.all([
      this.fetchPlaceMiniClouds(place),
      this.fetchFullCloud(photo),
    ]);

    const pinWorld = this.computePinWorldPosition(place);
    this.directorMutatedScene = true;
    this.containerLayer.loadPlaceClouds(miniClouds, pinWorld);
    this.loadedContainerPlaceId = place.id;
    this.lastGridLayoutSignature = "";

    this.fullCloudLayer.setCloud(fullCloud);
    this.loadedFullCloudKey = getFullCloudKey(photo);
    this.activePhotoIndex = resolvedIndex;
    this.cameraRig.setActivePhoto(photo);
    this.activeSlots = computeAdaptiveGrid(
      place.photos.length,
      this.cameraRig.viewportAspect,
    );
  }

  renderAtEvalState(
    state: SceneEvalState,
    width?: number,
    height?: number,
  ): void {
    const renderW = width ?? this.viewportWidth;
    const renderH = height ?? this.viewportHeight;

    if (width !== undefined && height !== undefined) {
      const targetW = Math.max(1, Math.round(width));
      const targetH = Math.max(1, Math.round(height));
      this.renderer.getSize(this.tmpRendererSize);
      if (
        this.renderer.getPixelRatio() !== 1 ||
        this.tmpRendererSize.x !== targetW ||
        this.tmpRendererSize.y !== targetH
      ) {
        this.renderer.setPixelRatio(1);
        this.renderer.setSize(targetW, targetH, false);
        this.earthLayer.setPixelRatio(1);
      }
    }

    this.cameraRig.setViewport(renderW, renderH);

    // Bridge smoothly from #000000 (0) to #08080a (1) via backdropBlend.
    this.tmpBgColor
      .copy(BLACK_COLOR)
      .lerp(GLOBE_BG_COLOR, clamp01(state.backdropBlend));
    this.renderer.setClearColor(this.tmpBgColor, 1);

    const place = state.activePlaceId
      ? (this.placesById.get(state.activePlaceId) ?? null)
      : null;
    const photoIdx =
      place && state.activePhotoId
        ? Math.max(
            0,
            place.photos.findIndex((p) => p.id === state.activePhotoId),
          )
        : this.activePhotoIndex;
    const photo = place?.photos[photoIdx] ?? null;

    if (photo) {
      this.cameraRig.setActivePhoto(photo);
    }
    this.cameraRig.applyDeterministicPose(state);

    // Scrubbing backwards resets the ripple rising-edge latch.
    if (state.timeSec < this.directorLastTimeSec) {
      this.directorRippleActivePrev = false;
    }
    this.directorLastTimeSec = state.timeSec;

    this.earthLayer.applyEvalState(state);

    if (
      state.impactRippleActive &&
      !this.directorRippleActivePrev &&
      place !== null
    ) {
      const unitPin = latLonToVec3(place.lat, place.lon, 1.0);
      this.earthLayer.triggerRipple(unitPin, state.timeSec, 1.35);
    }
    this.directorRippleActivePrev = state.impactRippleActive;

    const pinWorld = place
      ? this.computePinWorldPosition(place)
      : this.tmpPinWorld.set(0, 0, GLOBE_RADIUS);

    const slots = place
      ? computeAdaptiveGrid(place.photos.length, this.cameraRig.viewportAspect)
      : [];
    const showContainerLayer =
      state.containerVisible &&
      place !== null &&
      this.loadedContainerPlaceId === place.id;
    this.containerLayer.setVisible(showContainerLayer);

    if (place && showContainerLayer) {
      let layoutCamera = this.cameraRig.camera;
      if (
        state.phase === "merge_to_pin" &&
        state.containerAnchorDistance !== undefined
      ) {
        this.tmpAnchorCamera.copy(this.cameraRig.camera);
        this.tmpAnchorCamera.position.set(0, 0, state.containerAnchorDistance);
        this.tmpAnchorCamera.lookAt(0, 0, 0);
        this.tmpAnchorCamera.updateMatrixWorld(true);
        layoutCamera = this.tmpAnchorCamera;
      }
      this.containerLayer.setGridLayout(slots, layoutCamera);
      this.lastGridLayoutSignature = "";
      this.containerLayer.setHoverIndex(-1, 0, 0);
      this.containerLayer.updateUniforms({
        timeSec: state.timeSec,
        openProgress: state.mergeProgress > 0.0001 ? 1.0 : state.containerOpacity,
        mergeProgress: state.mergeProgress,
        dimOthersIndex: -1,
        dimOthersAmount: 0,
        targetPinWorld: pinWorld,
        viewportHeight: renderH,
        backdropOpacity: state.containerOpacity,
      });
    }

    const showFullLayer =
      state.fullVisible &&
      state.fullOpacity > 0.001 &&
      photo !== null &&
      this.loadedFullCloudKey === getFullCloudKey(photo);
    this.fullCloudLayer.setVisible(showFullLayer);

    if (showFullLayer) {
      this.fullCloudLayer.setCameraBasis(this.cameraRig.camera);
      this.fullCloudLayer.setCrossfade(1 - state.fullOpacity, state.fullOpacity);
      this.containerLayer.getSlotWorldCenter(photoIdx, this.tmpCellCenter);
      const cellScale = this.containerLayer.getSlotWorldScale(photoIdx);
      const shiftWeight = state.livingShiftEnabled
        ? state.phase === "collapse_to_container"
          ? smoothstep(0.0, 0.25, state.collapseProgress)
          : 1.0
        : 0.0;
      this.fullCloudLayer.update(
        state.timeSec,
        shiftWeight,
        renderH,
        state.collapseProgress,
        this.tmpCellCenter,
        cellScale,
      );
    }

    // UI Chrome visibility strictly follows hideChrome.
    const showPublicChrome = !state.hideChrome;
    this.chromeHeader.classList.toggle(
      "is-hidden",
      !showPublicChrome || state.level === "full",
    );
    this.globeHint.classList.toggle(
      "is-hidden",
      !showPublicChrome || state.level !== "globe",
    );

    const showBeacons =
      showPublicChrome && state.showBeacons && state.earthVisible;
    this.beaconOverlay.setVisible(showBeacons);
    if (showBeacons) {
      const markers = computeScreenClusters(
        this.manifest.places,
        this.earthLayer.getGlobeMatrix(),
        this.cameraRig.camera,
        { width: renderW, height: renderH },
        CLUSTER_RADIUS_PX,
      );
      this.beaconOverlay.update(markers, { width: renderW, height: renderH });
    }

    this.containerOverlay.applyState({
      visible: state.containerVisible && state.containerOpacity > 0.01 && place !== null,
      opacity: state.containerOpacity,
      place,
      slots,
      interactive: showPublicChrome,
      showTitleOnly: state.hideChrome,
      loading: false,
      error: null,
    });

    this.fullCloudHud.applyState({
      visible: showPublicChrome && state.fullVisible && state.fullOpacity > 0.01,
      opacity: state.fullOpacity,
      place,
      photo,
      livingShiftEnabled: state.livingShiftEnabled,
      loading: false,
      error: null,
    });

    this.renderer.render(this.scene, this.cameraRig.camera);
  }

  dispose(): void {
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }

    const canvas = this.renderer.domElement;
    window.removeEventListener("resize", this.boundResize);
    window.removeEventListener("keydown", this.boundKeyDown);
    canvas.removeEventListener("pointerdown", this.boundPointerDown);
    window.removeEventListener("pointermove", this.boundPointerMove);
    window.removeEventListener("pointerup", this.boundPointerUp);
    window.removeEventListener("pointercancel", this.boundPointerUp);
    canvas.removeEventListener("wheel", this.boundWheel);
    canvas.removeEventListener("contextmenu", this.boundContextMenu);
    canvas.removeEventListener("dblclick", this.boundDoubleClick);

    this.beaconOverlay.dispose();
    this.containerOverlay.dispose();
    this.fullCloudHud.dispose();
    this.chromeHeader.remove();
    this.globeHint.remove();

    this.earthLayer.dispose();
    this.containerLayer.dispose();
    this.fullCloudLayer.dispose();
    this.miniCloudCache.clear();
    this.fullCloudCache.clear();
    this.renderer.dispose();
    canvas.remove();
  }

  private startLoop(): void {
    const tick = (nowMs: number) => {
      this.rafId = requestAnimationFrame(tick);
      if (this.interactivePaused) {
        this.lastFrameMs = nowMs;
        return;
      }
      const rawDt = (nowMs - this.lastFrameMs) * 0.001;
      this.lastFrameMs = nowMs;
      const dtSec = Math.min(Math.max(rawDt, 0), 0.05);
      this.renderInteractiveFrame(dtSec);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  private renderInteractiveFrame(dtSec: number): void {
    this.simTimeSec += dtSec;
    const { snapshot, impactRipplePlaceId } = this.transitions.step(dtSec);

    if (impactRipplePlaceId) {
      const ripplePlace = this.placesById.get(impactRipplePlaceId);
      if (ripplePlace) {
        this.tmpPinLocal.copy(
          latLonToVec3(ripplePlace.lat, ripplePlace.lon, 1.0),
        );
        this.earthLayer.triggerRipple(this.tmpPinLocal, this.earthTimeSec, 1.35);
      }
    }

    const activePlace = snapshot.activePlaceId
      ? (this.placesById.get(snapshot.activePlaceId) ?? null)
      : null;
    const activePhoto =
      activePlace && snapshot.activePhotoId
        ? (activePlace.photos.find((p) => p.id === snapshot.activePhotoId) ??
          null)
        : null;

    // Level 3 settled: skip EarthLayer and ContainerLayer completely.
    const fullSettledReady =
      snapshot.phase === "full" &&
      activePhoto !== null &&
      this.loadedFullCloudKey === getFullCloudKey(activePhoto);

    if (fullSettledReady) {
      this.cameraRig.setActivePhoto(activePhoto);
      this.cameraRig.applyFullCloudInteractivePose();
      this.earthLayer.setVisible(false);
      this.containerLayer.setVisible(false);

      this.fullCloudLayer.setVisible(true);
      this.fullCloudLayer.setCameraBasis(this.cameraRig.camera);
      this.fullCloudLayer.setCrossfade(0, 1);
      this.containerLayer.getSlotWorldCenter(
        this.activePhotoIndex,
        this.tmpCellCenter,
      );
      this.fullCloudLayer.update(
        this.simTimeSec,
        this.livingShiftEnabled,
        this.viewportHeight,
        0,
        this.tmpCellCenter,
        this.containerLayer.getSlotWorldScale(this.activePhotoIndex),
      );

      this.updateInteractiveOverlays(snapshot, activePlace, activePhoto);
      this.renderer.render(this.scene, this.cameraRig.camera);
      return;
    }

    // Update globe rotation/tween/inertia only while not frozen.
    if (snapshot.phase === "closing_container") {
      if (
        this.pendingCloseTween !== null &&
        snapshot.phaseProgress >= CLOSE_CAMERA_PULLBACK_START_FRAC
      ) {
        this.globeTween = this.pendingCloseTween;
        this.pendingCloseTween = null;
      }
    } else {
      this.pendingCloseTween = null;
    }

    if (!snapshot.earthFrozen) {
      this.updateGlobeMotion(dtSec, snapshot.phase);
    }

    const globePose = this.cameraRig.getGlobeState();
    this.earthLayer.setVisible(snapshot.earthVisible);
    this.earthLayer.setFrozen(snapshot.earthFrozen);
    this.earthLayer.setDimFactor(snapshot.earthDimFactor);
    this.earthLayer.setArcsVisible(snapshot.earthVisible);
    this.earthLayer.setRotation(globePose.lat, globePose.lon);

    if (!snapshot.earthFrozen && snapshot.earthVisible) {
      this.earthTimeSec += dtSec;
      this.maybeTriggerAmbientRipple();
      this.earthLayer.update(this.earthTimeSec);
    }

    if (snapshot.phase === "opening_full" || snapshot.phase === "closing_full") {
      this.cameraRig.setActivePhoto(activePhoto);
      this.cameraRig.applyBlendedInteractivePose(snapshot.collapseProgress);
    } else {
      this.cameraRig.applyGlobeInteractivePose();
    }

    const pinWorld = activePlace
      ? this.computePinWorldPosition(activePlace)
      : this.tmpPinWorld.set(0, 0, GLOBE_RADIUS);

    const showContainer =
      snapshot.containerVisible &&
      activePlace !== null &&
      this.loadedContainerPlaceId === activePlace.id;
    this.containerLayer.setVisible(showContainer);

    if (showContainer && activePlace) {
      if (this.activeSlots.length !== activePlace.photos.length) {
        this.activeSlots = computeAdaptiveGrid(
          activePlace.photos.length,
          this.cameraRig.viewportAspect,
        );
        this.lastGridLayoutSignature = "";
      }
      if (snapshot.phase !== "closing_container") {
        const gridSig = this.computeGridLayoutSignature(activePlace.id);
        if (gridSig !== this.lastGridLayoutSignature) {
          this.lastGridLayoutSignature = gridSig;
          this.containerLayer.setGridLayout(
            this.activeSlots,
            this.cameraRig.camera,
          );
        }
      }
      this.containerLayer.updateUniforms({
        timeSec: this.simTimeSec,
        openProgress:
          snapshot.mergeProgress > 0.0001 ? 1.0 : snapshot.containerOpenProgress,
        mergeProgress: snapshot.mergeProgress,
        dimOthersIndex: snapshot.dimOthersAmount > 0 ? this.activePhotoIndex : -1,
        dimOthersAmount: snapshot.dimOthersAmount,
        targetPinWorld: pinWorld,
        viewportHeight: this.viewportHeight,
        backdropOpacity: snapshot.containerOpacity,
      });
    }

    const showFull =
      snapshot.fullVisible &&
      activePhoto !== null &&
      this.loadedFullCloudKey === getFullCloudKey(activePhoto);
    this.fullCloudLayer.setVisible(showFull);

    if (showFull) {
      this.fullCloudLayer.setCameraBasis(this.cameraRig.camera);
      this.fullCloudLayer.setCrossfade(
        1 - snapshot.fullOpacity,
        snapshot.fullOpacity,
      );
      this.containerLayer.getSlotWorldCenter(
        this.activePhotoIndex,
        this.tmpCellCenter,
      );
      this.fullCloudLayer.update(
        this.simTimeSec,
        this.livingShiftEnabled,
        this.viewportHeight,
        snapshot.collapseProgress,
        this.tmpCellCenter,
        this.containerLayer.getSlotWorldScale(this.activePhotoIndex),
      );
    }

    this.updateInteractiveOverlays(snapshot, activePlace, activePhoto);
    this.renderer.render(this.scene, this.cameraRig.camera);
  }

  private updateInteractiveOverlays(
    snapshot: TransitionSnapshot,
    activePlace: PlaceEntry | null,
    activePhoto: PhotoEntry | null,
  ): void {
    this.chromeHeader.classList.toggle("is-hidden", snapshot.level === "full");
    this.globeHint.classList.toggle("is-hidden", snapshot.level !== "globe");

    this.beaconOverlay.setVisible(snapshot.showBeacons && snapshot.earthVisible);
    if (snapshot.showBeacons && snapshot.earthVisible) {
      const markers = computeScreenClusters(
        this.manifest.places,
        this.earthLayer.getGlobeMatrix(),
        this.cameraRig.camera,
        { width: this.viewportWidth, height: this.viewportHeight },
        CLUSTER_RADIUS_PX,
      );
      this.beaconOverlay.update(markers, {
        width: this.viewportWidth,
        height: this.viewportHeight,
      });
    }

    this.containerOverlay.applyState({
      visible:
        snapshot.containerVisible &&
        snapshot.containerOpacity > 0.01 &&
        activePlace !== null,
      opacity: snapshot.containerOpacity,
      place: activePlace,
      slots: this.activeSlots,
      interactive:
        snapshot.phase === "container" &&
        !this.containerLoading &&
        this.containerError === null,
      showTitleOnly: false,
      loading: this.containerLoading,
      error: this.containerError,
    });

    this.fullCloudHud.applyState({
      visible: snapshot.fullVisible && snapshot.fullOpacity > 0.01,
      opacity: snapshot.fullOpacity,
      place: activePlace,
      photo: activePhoto,
      livingShiftEnabled: this.livingShiftEnabled,
      loading: this.fullLoading,
      error: this.fullError,
    });
  }

  private updateGlobeMotion(dtSec: number, phase: TransitionPhase): void {
    if (this.globeTween) {
      const pose = this.cameraRig.getGlobeState();
      const alpha = 1 - Math.exp(-5.0 * dtSec);
      const nextLat = THREE.MathUtils.lerp(pose.lat, this.globeTween.lat, alpha);
      const nextLon = lerpAngleDeg(pose.lon, this.globeTween.lon, alpha);
      const nextDist = THREE.MathUtils.lerp(
        pose.distance,
        this.globeTween.distance,
        alpha,
      );
      this.cameraRig.setGlobeTarget(nextLat, nextLon, nextDist);

      const remaining =
        Math.abs(this.globeTween.lat - nextLat) +
        Math.abs(normalizeLonDeg(this.globeTween.lon - nextLon)) +
        Math.abs(this.globeTween.distance - nextDist) * 20;
      if (remaining < 0.08) {
        this.cameraRig.setGlobeTarget(
          this.globeTween.lat,
          this.globeTween.lon,
          this.globeTween.distance,
        );
        this.globeTween = null;
      }
      return;
    }

    if (this.isDragging) {
      return;
    }

    const moving = this.cameraRig.stepGlobeInertia(dtSec);
    if (
      !moving &&
      phase === "globe" &&
      this.simTimeSec - this.lastInteractionTimeSec > 2.2
    ) {
      const pose = this.cameraRig.getGlobeState();
      this.cameraRig.setGlobeTarget(
        pose.lat,
        normalizeLonDeg(pose.lon + AUTO_SPIN_DEG_PER_SEC * dtSec),
        pose.distance,
      );
    }
  }

  private maybeTriggerAmbientRipple(): void {
    if (this.earthTimeSec < this.nextAmbientRippleSec) {
      return;
    }
    this.nextAmbientRippleSec = this.earthTimeSec + 4.4;
    const places = this.manifest.places;
    if (places.length === 0) {
      return;
    }
    const idx = Math.floor(this.earthTimeSec * 0.37) % places.length;
    const place = places[idx];
    this.earthLayer.triggerRipple(
      latLonToVec3(place.lat, place.lon, 1.0),
      this.earthTimeSec,
      0.7,
    );
  }

  private computeGridLayoutSignature(placeId: string): string {
    const cam = this.cameraRig.camera;
    const e = cam.matrixWorld.elements;
    return (
      `${placeId}:${this.activeSlots.length}:${this.viewportWidth}x${this.viewportHeight}:` +
      `${cam.fov.toFixed(3)}:${e[0].toFixed(4)},${e[4].toFixed(4)},${e[8].toFixed(4)},` +
      `${e[12].toFixed(4)},${e[13].toFixed(4)},${e[14].toFixed(4)}`
    );
  }

  private computePinWorldPosition(place: PlaceEntry): THREE.Vector3 {
    const local = latLonToVec3(place.lat, place.lon, GLOBE_RADIUS);
    return this.tmpPinWorld
      .copy(local)
      .applyMatrix4(this.earthLayer.getGlobeMatrix());
  }

  private recomputeActiveGridLayout(): void {
    const snapshot = this.transitions.getSnapshot();
    const activePlace = snapshot.activePlaceId
      ? (this.placesById.get(snapshot.activePlaceId) ?? null)
      : null;
    if (!activePlace) {
      return;
    }
    this.activeSlots = computeAdaptiveGrid(
      activePlace.photos.length,
      this.cameraRig.viewportAspect,
    );
    this.lastGridLayoutSignature = "";
    this.containerLayer.setGridLayout(this.activeSlots, this.cameraRig.camera);
  }

  private handleSelectCluster(marker: ClusterMarker): void {
    if (this.transitions.getPhase() !== "globe") {
      return;
    }
    const target = this.cameraRig.computeClusterZoomTarget(marker);
    this.globeTween = target;
    this.lastInteractionTimeSec = this.simTimeSec;
  }

  private async handleSelectPlace(place: PlaceEntry): Promise<void> {
    if (!this.transitions.openPlace(place.id)) {
      return;
    }

    this.lastInteractionTimeSec = this.simTimeSec;
    this.containerError = null;
    this.containerLoading = !this.miniCloudCache.has(place.id);
    this.activeSlots = computeAdaptiveGrid(
      place.photos.length,
      this.cameraRig.viewportAspect,
    );

    const currentDist = this.cameraRig.getGlobeState().distance;
    this.globeTween = {
      lat: place.lat,
      lon: place.lon,
      distance: THREE.MathUtils.clamp(
        Math.min(currentDist, 2.65),
        MIN_GLOBE_DISTANCE,
        2.85,
      ),
    };

    this.earthLayer.triggerRipple(
      latLonToVec3(place.lat, place.lon, 1.0),
      this.earthTimeSec,
      0.85,
    );

    const isStillActive = (): boolean => {
      const currentPhase = this.transitions.getPhase();
      return (
        this.transitions.getSnapshot().activePlaceId === place.id &&
        (currentPhase === "opening_container" || currentPhase === "container")
      );
    };

    try {
      const clouds = await this.fetchPlaceMiniClouds(place);
      if (!isStillActive()) {
        return;
      }
      this.containerLayer.loadPlaceClouds(
        clouds,
        this.computePinWorldPosition(place),
      );
      this.loadedContainerPlaceId = place.id;
      this.lastGridLayoutSignature = "";
      this.containerLayer.setGridLayout(this.activeSlots, this.cameraRig.camera);
    } catch (error) {
      if (!isStillActive()) {
        return;
      }
      this.containerError =
        error instanceof Error
          ? error.message
          : "Failed to load location point clouds.";
    } finally {
      if (isStillActive()) {
        this.containerLoading = false;
      }
    }
  }

  private handleCloseContainer(): void {
    const snapshot = this.transitions.getSnapshot();
    const activePlace = snapshot.activePlaceId
      ? (this.placesById.get(snapshot.activePlaceId) ?? null)
      : null;
    const hasLoadedClouds =
      activePlace !== null && this.loadedContainerPlaceId === activePlace.id;

    if (!this.transitions.closeContainer(hasLoadedClouds)) {
      return;
    }
    this.containerError = null;
    this.containerLoading = false;
    this.lastInteractionTimeSec = this.simTimeSec;

    this.globeTween = null;
    if (activePlace && hasLoadedClouds) {
      this.pendingCloseTween = {
        lat: activePlace.lat,
        lon: activePlace.lon,
        distance: Math.max(this.cameraRig.getGlobeState().distance, 3.45),
      };
    } else {
      this.pendingCloseTween = null;
    }
  }

  private async handleSelectPhoto(
    index: number,
    photo: PhotoEntry,
  ): Promise<void> {
    if (!this.transitions.openPhoto(photo.id)) {
      return;
    }
    this.activePhotoIndex = index;
    this.fullError = null;
    this.fullLoading = !this.fullCloudCache.has(getFullCloudKey(photo));
    this.cameraRig.setActivePhoto(photo);
    this.cameraRig.resetToHome();

    const isStillActive = (): boolean => {
      const currentPhase = this.transitions.getPhase();
      return (
        this.transitions.getSnapshot().activePhotoId === photo.id &&
        (currentPhase === "opening_full" || currentPhase === "full")
      );
    };

    try {
      const cloud = await this.fetchFullCloud(photo);
      if (!isStillActive()) {
        return;
      }
      this.fullCloudLayer.setCloud(cloud);
      this.loadedFullCloudKey = getFullCloudKey(photo);
      this.fullCloudLayer.setCameraBasis(this.cameraRig.camera);
    } catch (error) {
      if (!isStillActive()) {
        return;
      }
      this.fullError =
        error instanceof Error
          ? error.message
          : "Failed to load full 3D point cloud.";
    } finally {
      if (isStillActive()) {
        this.fullLoading = false;
      }
    }
  }

  private handleCloseFull(): void {
    if (!this.transitions.closeFull()) {
      return;
    }
    this.fullError = null;
    this.fullLoading = false;
    this.cameraRig.resetToHome();
  }

  private async fetchPlaceMiniClouds(place: PlaceEntry): Promise<Glp1Data[]> {
    const cached = this.miniCloudCache.get(place.id);
    if (cached) {
      return cached;
    }
    const inflight = this.miniCloudInflight.get(place.id);
    if (inflight) {
      return inflight;
    }

    const promise = Promise.all(
      place.photos.map((photo) =>
        loadGlp1(resolveManifestAssetUrl(photo.mini_cloud)),
      ),
    )
      .then((clouds) => {
        this.miniCloudCache.set(place.id, clouds);
        return clouds;
      })
      .finally(() => {
        this.miniCloudInflight.delete(place.id);
      });

    this.miniCloudInflight.set(place.id, promise);
    return promise;
  }

  private async fetchFullCloud(photo: PhotoEntry): Promise<Glp1Data> {
    const key = getFullCloudKey(photo);
    const cached = this.fullCloudCache.get(key);
    if (cached) {
      return cached;
    }
    const inflight = this.fullCloudInflight.get(key);
    if (inflight) {
      return inflight;
    }

    const promise = loadGlp1(resolveManifestAssetUrl(photo.full_cloud))
      .then((cloud) => {
        this.fullCloudCache.set(key, cloud);
        return cloud;
      })
      .finally(() => {
        this.fullCloudInflight.delete(key);
      });

    this.fullCloudInflight.set(key, promise);
    return promise;
  }

  private handleResize(): void {
    if (this.interactivePaused) {
      return;
    }
    this.restoreInteractiveViewport();
  }

  private handleKeyDown(event: KeyboardEvent): void {
    if (this.interactivePaused) {
      return;
    }
    const target = event.target as HTMLElement | null;
    if (
      target &&
      (target.tagName === "INPUT" ||
        target.tagName === "TEXTAREA" ||
        target.tagName === "SELECT" ||
        target.isContentEditable)
    ) {
      return;
    }

    if (event.key === "Escape") {
      const phase = this.transitions.getPhase();
      if (phase === "full" || phase === "opening_full") {
        this.handleCloseFull();
      } else if (phase === "container" || phase === "opening_container") {
        this.handleCloseContainer();
      }
      return;
    }

    if (
      (event.key === "r" || event.key === "R") &&
      !event.ctrlKey &&
      !event.metaKey &&
      !event.altKey
    ) {
      if (this.transitions.getSnapshot().level === "full") {
        this.cameraRig.resetToHome();
      }
    }
  }

  private handlePointerDown(event: PointerEvent): void {
    if (this.interactivePaused) {
      return;
    }
    this.activePointers.set(event.pointerId, {
      x: event.clientX,
      y: event.clientY,
    });
    if (this.activePointers.size === 2) {
      const pts = [...this.activePointers.values()];
      this.lastPinchDistance = Math.hypot(
        pts[1].x - pts[0].x,
        pts[1].y - pts[0].y,
      );
      this.isDragging = false;
      return;
    }
    const phase = this.transitions.getPhase();
    if (phase === "globe" || phase === "full") {
      this.isDragging = true;
      this.dragButton = event.button;
      this.globeTween = null;
      this.pendingCloseTween = null;
      this.lastInteractionTimeSec = this.simTimeSec;
    }
  }

  private handlePointerMove(event: PointerEvent): void {
    if (this.interactivePaused) {
      return;
    }
    const prev = this.activePointers.get(event.pointerId);
    if (!prev) {
      return;
    }
    const dx = event.clientX - prev.x;
    const dy = event.clientY - prev.y;
    prev.x = event.clientX;
    prev.y = event.clientY;

    const phase = this.transitions.getPhase();
    if (this.activePointers.size === 2) {
      const pts = [...this.activePointers.values()];
      const pinchDist = Math.hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y);
      const delta = (this.lastPinchDistance - pinchDist) * 2.5;
      this.lastPinchDistance = pinchDist;
      if (phase === "globe") {
        this.cameraRig.zoomGlobeBy(delta);
      } else if (phase === "full") {
        this.cameraRig.zoomFullCloudBy(delta);
      }
      this.lastInteractionTimeSec = this.simTimeSec;
      return;
    }

    if (!this.isDragging) {
      return;
    }
    this.lastInteractionTimeSec = this.simTimeSec;

    if (phase === "globe") {
      this.cameraRig.rotateGlobeBy(dx, dy);
    } else if (phase === "full") {
      if (this.dragButton === 2 || event.shiftKey) {
        this.cameraRig.panFullCloudBy(dx, dy);
      } else {
        this.cameraRig.orbitFullCloudBy(dx, dy);
      }
    }
  }

  private handlePointerUp(event: PointerEvent): void {
    this.activePointers.delete(event.pointerId);
    if (this.activePointers.size < 2) {
      this.lastPinchDistance = 0;
    }
    if (this.activePointers.size === 0) {
      this.isDragging = false;
    }
  }

  private handleWheel(event: WheelEvent): void {
    if (this.interactivePaused) {
      return;
    }
    const phase = this.transitions.getPhase();
    if (phase === "globe") {
      event.preventDefault();
      this.globeTween = null;
      this.pendingCloseTween = null;
      this.cameraRig.zoomGlobeBy(event.deltaY);
      this.lastInteractionTimeSec = this.simTimeSec;
    } else if (phase === "full") {
      event.preventDefault();
      this.cameraRig.zoomFullCloudBy(event.deltaY);
    }
  }
}
