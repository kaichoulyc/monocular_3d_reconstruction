import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import {
  createCameraMotionSampler,
  evaluateCameraMotion,
  sampleCameraPathPositions,
} from "./cameraPath.js";
import {
  appendCacheBust,
  computeFlyToCameraPose,
  computeFrontAnchoredZ,
  defaultSwayParams,
  isHangingSwayType,
  isLightPropType,
  isObjectWindEnabled,
  normalizeDisplayMode,
} from "./hybridHelpers.js";
import { LightFx, gltfToCvPosition } from "./lightFx.js";
import {
  buildSplatEffectsModifier,
  createSplatEffectsUniforms,
} from "./splatEffectsDyno.js";
import { WaterFx } from "./waterFx.js";

const TWEEN_DURATION_MS = 420;
const CLICK_DRAG_THRESHOLD_PX = 5;

function disposeMaterial(mat, seenTextures = null) {
  if (!mat) return;
  const list = Array.isArray(mat) ? mat : [mat];
  for (const m of list) {
    if (m.map && typeof m.map.dispose === "function") {
      if (!seenTextures || !seenTextures.has(m.map)) {
        if (seenTextures) seenTextures.add(m.map);
        m.map.dispose();
      }
    }
    if (typeof m.dispose === "function") m.dispose();
  }
}

function disposeObjectTree(root, seenGeoms = new Set(), seenMats = new Set()) {
  if (!root) return;
  root.traverse((node) => {
    if (node.geometry && typeof node.geometry.dispose === "function") {
      seenGeoms.add(node.geometry);
    }
    if (node.userData?.unlitMat) seenMats.add(node.userData.unlitMat);
    if (node.userData?.litMat) seenMats.add(node.userData.litMat);
    if (node.material) {
      const mats = Array.isArray(node.material) ? node.material : [node.material];
      for (const m of mats) seenMats.add(m);
    }
  });
}

function disposeSplatMesh(splat) {
  if (!splat) return;
  if (splat.parent) splat.parent.remove(splat);
  if (typeof splat.dispose === "function") {
    try {
      splat.dispose();
    } catch {
      // Ignore upstream Spark disposal quirks during teardown.
    }
  }
}

function cubicOut(t) {
  return 1 - Math.pow(1 - t, 3);
}

export class HybridEngine {
  constructor(container, callbacks = {}) {
    this.container = container;
    this.callbacks = callbacks;
    this.disposed = false;
    this.paused = false;
    this.rafId = 0;
    this.loadToken = 0;
    this.accentHex = callbacks.accentHex ?? 0xf5a623;

    const width = Math.max(1, container.clientWidth || window.innerWidth);
    const height = Math.max(1, container.clientHeight || window.innerHeight);

    this.renderer = new THREE.WebGLRenderer({ antialias: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(width, height);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.NoToneMapping;
    this.renderer.domElement.style.display = "block";
    this.renderer.domElement.style.width = "100%";
    this.renderer.domElement.style.height = "100%";
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(callbacks.bgHex ?? 0x0b0c0f);

    this.camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 5000);
    this.camera.position.set(0, 0, 0);

    this.spark = new SparkRenderer({ renderer: this.renderer });
    this.scene.add(this.spark);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.addEventListener("start", () => {
      this.tween = null;
      if (this.cameraPreview) {
        this.cameraPreview = null;
        this.cameraPreviewSampler = null;
        this.callbacks.onPreviewOverlayOpacity?.(null);
        this.callbacks.onCameraPreviewChange?.(false);
      }
    });

    this.ambientLight = new THREE.AmbientLight(0xffffff, 0.55);
    this.scene.add(this.ambientLight);
    this.hemiLight = new THREE.HemisphereLight(0xffffff, 0x475569, 1.35);
    this.scene.add(this.hemiLight);
    this.dirLight = new THREE.DirectionalLight(0xffffff, 1.1);
    this.dirLight.position.set(3, 6, 5);
    this.scene.add(this.dirLight);
    this.fillLight = new THREE.DirectionalLight(0xdbeafe, 0.45);
    this.fillLight.position.set(-4, 2, -3);
    this.scene.add(this.fillLight);

    // Scene effects & animation subsystems (Phase 1-4)
    this.dynoFxA = createSplatEffectsUniforms(0.0);
    this.dynoFxB = createSplatEffectsUniforms(0.5);
    this.lightFx = new LightFx(this.scene);
    this.waterFx = new WaterFx(this.scene);
    this.waterPhaseBMesh = null;
    this.waterPhaseBPly = null;
    this.effects = null;
    this.lightBoost = 1.0;
    this.raySpeed = 1.0;
    this.playing = true;
    this.placingLight = false;
    this.animTime = 0;
    this.lastFrameMs = performance.now();

    // Wireframe selection & hover helpers synced to active accent color.
    this.tempBox = new THREE.Box3();
    this.tempVec = new THREE.Vector3();
    this.selectedHelper = new THREE.Box3Helper(
      new THREE.Box3(),
      new THREE.Color(this.accentHex),
    );
    this.selectedHelper.visible = false;
    this.selectedHelper.renderOrder = 20;
    this.scene.add(this.selectedHelper);

    this.hoverHelper = new THREE.Box3Helper(
      new THREE.Box3(),
      new THREE.Color(this.accentHex),
    );
    this.hoverHelper.visible = false;
    this.hoverHelper.material.transparent = true;
    this.hoverHelper.material.opacity = 0.48;
    this.hoverHelper.renderOrder = 19;
    this.scene.add(this.hoverHelper);

    this.cameraPathGroup = new THREE.Group();
    this.cameraPathGroup.name = "splat-studio-camera-path";
    this.cameraPathGroup.renderOrder = 22;
    this.cameraPathGroup.visible = false;
    this.scene.add(this.cameraPathGroup);
    this.cameraPathMotion = null;
    this.cameraPathVisible = true;
    this.cameraPreview = null;
    this.cameraPreviewSampler = null;
    this.previewMotionDurationSec = 6;
    this.exportLoopDurationOverride = null;
    this.offlineExportState = null;

    this.raycaster = new THREE.Raycaster();
    this.pointerNdc = new THREE.Vector2();
    this.pointerDownPos = null;
    this.hoverPending = null;
    this.hoveredId = null;
    this.tween = null;

    this.baseUrl = "";
    this.state = {
      mode: "hybrid",
      shading: "unlit",
      brightness: 1.0,
      wireframe: false,
      selectedId: null,
      streetMesh: null,
      fusedMesh: null,
      fusedPly: null,
      fusedPromise: null,
      fusedLoading: false,
      objects: [],
      defaultTarget: new THREE.Vector3(0, 0, -20),
      defaultFov: 45,
      cameraMeta: null,
      streetSplats: null,
    };

    this.lastTagKey = "";
    this.lastQuatKey = "";
    this.frames = 0;
    this.lastFpsTime = performance.now();

    this._bindEvents();
    this._startLoop();
  }

  _bindEvents() {
    this.resizeObserver = new ResizeObserver(() => this._handleResize());
    this.resizeObserver.observe(this.container);

    const dom = this.renderer.domElement;
    this._onPointerDown = (evt) => {
      if (evt.button !== 0) return;
      this.pointerDownPos = { x: evt.clientX, y: evt.clientY };
    };
    this._onPointerUp = (evt) => {
      if (!this.pointerDownPos || evt.button !== 0) return;
      const dist = Math.hypot(
        evt.clientX - this.pointerDownPos.x,
        evt.clientY - this.pointerDownPos.y,
      );
      this.pointerDownPos = null;
      if (dist >= CLICK_DRAG_THRESHOLD_PX) return;
      if (this.placingLight) {
        const pt = this._pickWorldPointAt(evt.clientX, evt.clientY);
        if (pt) {
          this.callbacks.onPlaceLight?.(gltfToCvPosition([pt.x, pt.y, pt.z]));
        }
        return;
      }
      const hitId = this._pickObjectAt(evt.clientX, evt.clientY);
      this.selectObject(hitId);
      this.callbacks.onSelect?.(hitId);
    };
    this._onPointerMove = (evt) => {
      this.hoverPending = { x: evt.clientX, y: evt.clientY };
    };
    this._onPointerLeave = () => {
      this.hoverPending = null;
      this._setHoveredId(null);
    };
    dom.addEventListener("pointerdown", this._onPointerDown);
    dom.addEventListener("pointerup", this._onPointerUp);
    dom.addEventListener("pointermove", this._onPointerMove);
    dom.addEventListener("pointerleave", this._onPointerLeave);
  }

  _handleResize() {
    if (this.disposed) return;
    const width = this.container.clientWidth;
    const height = this.container.clientHeight;
    if (!width || !height) return;
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
    if (this.paused) {
      this.renderer.render(this.scene, this.camera);
    }
  }

  _pickObjectAt(clientX, clientY) {
    const showObjects =
      this.state.mode === "hybrid" || this.state.mode === "meshes";
    if (!showObjects || this.state.objects.length === 0) return null;
    const rect = this.renderer.domElement.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    this.pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    this.pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointerNdc, this.camera);
    const targets = [];
    for (const item of this.state.objects) {
      if (item.root.visible) targets.push(item.root);
    }
    if (targets.length === 0) return null;
    const hits = this.raycaster.intersectObjects(targets, true);
    if (!hits.length) return null;
    let node = hits[0].object;
    while (node) {
      if (node.userData?.hybridObjectId) return node.userData.hybridObjectId;
      node = node.parent;
    }
    return null;
  }

  _setHoveredId(id) {
    if (this.hoveredId === id) return;
    this.hoveredId = id;
    this.renderer.domElement.style.cursor = id ? "pointer" : "grab";
    this._updateHelpers();
    this.callbacks.onHover?.(id);
  }

  _updateHelpers() {
    const showObjects =
      this.state.mode === "hybrid" || this.state.mode === "meshes";
    const sel = showObjects
      ? this.state.objects.find((o) => o.id === this.state.selectedId)
      : null;
    if (sel && sel.display === "mesh") {
      this.selectedHelper.box.setFromObject(sel.root);
      this.selectedHelper.visible = !this.selectedHelper.box.isEmpty();
    } else {
      this.selectedHelper.visible = false;
    }

    const hov =
      showObjects && this.hoveredId && this.hoveredId !== this.state.selectedId
        ? this.state.objects.find((o) => o.id === this.hoveredId)
        : null;
    if (hov && hov.display === "mesh") {
      this.hoverHelper.box.setFromObject(hov.root);
      this.hoverHelper.visible = !this.hoverHelper.box.isEmpty();
    } else {
      this.hoverHelper.visible = false;
    }
  }

  _emitProjectedTag() {
    if (!this.callbacks.onProjectedTag) return;
    const showObjects =
      this.state.mode === "hybrid" || this.state.mode === "meshes";
    const targetId = this.hoveredId || this.state.selectedId;
    const item =
      showObjects && targetId
        ? this.state.objects.find((o) => o.id === targetId && o.display === "mesh")
        : null;
    if (!item) {
      if (this.lastTagKey !== "") {
        this.lastTagKey = "";
        this.callbacks.onProjectedTag(null);
      }
      return;
    }
    this.tempBox.setFromObject(item.root);
    if (this.tempBox.isEmpty()) return;
    const cx = (this.tempBox.min.x + this.tempBox.max.x) * 0.5;
    const cz = (this.tempBox.min.z + this.tempBox.max.z) * 0.5;
    this.tempVec.set(cx, this.tempBox.max.y, cz);
    this.tempVec.project(this.camera);
    const width = this.container.clientWidth;
    const height = this.container.clientHeight;
    const visible =
      this.tempVec.z >= -1 &&
      this.tempVec.z <= 1 &&
      this.tempVec.x >= -1.05 &&
      this.tempVec.x <= 1.05 &&
      this.tempVec.y >= -1.05 &&
      this.tempVec.y <= 1.05;
    if (!visible) {
      if (this.lastTagKey !== "") {
        this.lastTagKey = "";
        this.callbacks.onProjectedTag(null);
      }
      return;
    }
    const x = Math.round((this.tempVec.x * 0.5 + 0.5) * width);
    const y = Math.round((-this.tempVec.y * 0.5 + 0.5) * height);
    const isSelected = item.id === this.state.selectedId;
    const key = `${item.id}:${x}:${y}:${isSelected}`;
    if (key === this.lastTagKey) return;
    this.lastTagKey = key;
    this.callbacks.onProjectedTag({
      id: item.id,
      label: item.label,
      depth_m: item.depth_m,
      x,
      y,
      selected: isSelected,
    });
  }

  _emitOrientation() {
    if (!this.callbacks.onOrientation) return;
    const q = this.camera.quaternion;
    const key = `${q.x.toFixed(2)},${q.y.toFixed(2)},${q.z.toFixed(2)},${q.w.toFixed(2)}`;
    if (key === this.lastQuatKey) return;
    this.lastQuatKey = key;
    this.callbacks.onOrientation([q.x, q.y, q.z, q.w]);
  }

  _pickWorldPointAt(clientX, clientY) {
    const rect = this.renderer.domElement.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    this.pointerNdc.x = ((clientX - rect.left) / rect.width) * 2 - 1;
    this.pointerNdc.y = -((clientY - rect.top) / rect.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointerNdc, this.camera);
    const targets = this.state.objects
      .filter((o) => o.root.visible)
      .map((o) => o.root);
    if (targets.length > 0) {
      const hits = this.raycaster.intersectObjects(targets, true);
      if (hits.length > 0) return hits[0].point;
    }
    const dist = Math.max(
      4,
      Math.min(180, this.state.cameraMeta?.pivot_depth_m || 25),
    );
    const pt = new THREE.Vector3();
    this.raycaster.ray.at(dist, pt);
    return pt;
  }

  _updateEffectsFrame(dtSec) {
    const loopDur =
      this.exportLoopDurationOverride ??
      this.cameraPreviewSampler?.timeline?.totalDurationSec ??
      Math.max(0.5, Number(this.effects?.loop_duration_s) || 4.0);
    if (this.playing) {
      this.animTime += dtSec;
    }
    const t = this.animTime;
    const dynoT = ((t % loopDur) + loopDur) % loopDur;
    for (const fx of [this.dynoFxA, this.dynoFxB]) {
      fx.uTime.value = dynoT;
      fx.uLoopDuration.value = loopDur;
    }
    this.lightFx.update(
      this.camera,
      t,
      loopDur,
      [this.dynoFxA, this.dynoFxB],
      this.lightBoost,
      this.raySpeed,
    );
    this.waterFx.update(t, loopDur);
    const wind = Math.max(0, Number(this.effects?.wind_sway ?? 1.0));
    const windTypes = Array.isArray(this.effects?.wind_object_types)
      ? this.effects.wind_object_types
      : null;
    const omega = (2 * Math.PI) / loopDur;
    const useUnlit = this.state.shading === "unlit" || this.state.wireframe;
    for (const item of this.state.objects) {
      if (!item.root.visible) continue;
      const windOn =
        wind > 0.0001 &&
        item.baseSwayAmp > 0 &&
        isObjectWindEnabled(item, windTypes);
      if (windOn) {
        const amp = item.baseSwayAmp * wind;
        item.root.rotation.z = Math.sin(omega * t + item.swayPhase) * amp;
        item.root.rotation.x =
          Math.cos(omega * t + item.swayPhase * 1.3) * amp * 0.5;
      } else if (item.root.rotation.z !== 0 || item.root.rotation.x !== 0) {
        item.root.rotation.z = 0;
        item.root.rotation.x = 0;
      }
      if (item.hasGlow && item.glowMeshes?.length) {
        const wave =
          0.55 * Math.sin(omega * 2 * t + item.swayPhase) +
          0.3 * Math.sin(omega * 4 * t + item.swayPhase * 1.7) +
          0.15 * Math.cos(omega * 6 * t);
        const pulse =
          Math.max(0.75, 1.0 + 0.34 * wave) * Math.min(1.8, this.lightBoost);
        const glowAmt = Math.max(0.0, (pulse - 0.65) * 0.55);
        for (const gm of item.glowMeshes) {
          if (gm.node) {
            const mat = useUnlit ? gm.unlitMat : gm.litMat;
            mat.wireframe = this.state.wireframe;
            gm.node.material = mat;
          }
          if (useUnlit) {
            gm.unlitMat.color
              .copy(gm.baseUnlitColor)
              .multiplyScalar(this.state.brightness * (0.95 + 0.25 * pulse));
          } else {
            gm.litMat.emissive.copy(gm.tintColor);
            gm.litMat.emissiveIntensity = glowAmt * this.state.brightness;
          }
        }
      }
    }
  }

  _startLoop() {
    if (this.rafId || this.disposed || this.paused) return;
    this.lastFrameMs = performance.now();
    const tick = () => {
      if (this.disposed || this.paused) {
        this.rafId = 0;
        return;
      }
      this.rafId = requestAnimationFrame(tick);
      const nowMs = performance.now();
      const dtSec = Math.min(0.1, Math.max(0, (nowMs - this.lastFrameMs) / 1000));
      this.lastFrameMs = nowMs;

      if (this.hoverPending) {
        const pt = this.hoverPending;
        this.hoverPending = null;
        this._setHoveredId(this._pickObjectAt(pt.x, pt.y));
      }

      if (this.tween) {
        const elapsed = nowMs - this.tween.startTime;
        const t = Math.min(1, elapsed / TWEEN_DURATION_MS);
        const eased = cubicOut(t);
        this.camera.position.lerpVectors(
          this.tween.fromPos,
          this.tween.toPos,
          eased,
        );
        this.controls.target.lerpVectors(
          this.tween.fromTarget,
          this.tween.toTarget,
          eased,
        );
        if (Number.isFinite(this.tween.toFov) && Number.isFinite(this.tween.fromFov)) {
          this.camera.fov =
            this.tween.fromFov + (this.tween.toFov - this.tween.fromFov) * eased;
          this.camera.updateProjectionMatrix();
        }
        if (t >= 1) this.tween = null;
      }

      this._updateEffectsFrame(dtSec);
      if (this.cameraPreviewSampler) {
        const loopDur = this.cameraPreviewSampler.timeline.totalDurationSec;
        const t = ((this.animTime % loopDur) + loopDur) % loopDur;
        this.applyCameraPose(this.cameraPreviewSampler.evaluateAtTime(t));
        const ov = this.cameraPreviewSampler.motion.overlay_transition.enabled
          ? this.cameraPreviewSampler.overlayOpacityAtTime(t)
          : null;
        this.callbacks.onPreviewOverlayOpacity?.(ov);
      } else if (this.cameraPreview) {
        const loopDur = Math.max(0.5, Number(this.effects?.loop_duration_s) || 6.0);
        const u = (((this.animTime % loopDur) + loopDur) % loopDur) / loopDur;
        const pose = evaluateCameraMotion(
          this.cameraPreview,
          this.getHomeCameraPose(),
          u,
        );
        this.applyCameraPose(pose);
      } else {
        this.controls.update();
      }
      this.renderer.render(this.scene, this.camera);
      this._emitProjectedTag();
      this._emitOrientation();

      this.frames += 1;
      const now = performance.now();
      if (now - this.lastFpsTime > 1000) {
        const fps = Math.round((this.frames * 1000) / (now - this.lastFpsTime));
        this.callbacks.onFps?.(fps);
        this.frames = 0;
        this.lastFpsTime = now;
      }
    };
    this.rafId = requestAnimationFrame(tick);
  }

  setPaused(paused) {
    const next = Boolean(paused);
    if (this.paused === next) return;
    this.paused = next;
    if (next) {
      if (this.rafId) {
        cancelAnimationFrame(this.rafId);
        this.rafId = 0;
      }
    } else {
      this._handleResize();
      this.lastFpsTime = performance.now();
      this.frames = 0;
      this._startLoop();
    }
  }

  setAccentHex(hex) {
    if (!Number.isFinite(hex)) return;
    this.accentHex = hex;
    this.selectedHelper.material.color.setHex(hex);
    this.hoverHelper.material.color.setHex(hex);
    this.lightFx?.setAccentHex?.(hex);
    if (this.cameraPathMotion) {
      this.setCameraPathOverlay(this.cameraPathMotion, this.cameraPathVisible);
    }
  }

  setBackgroundHex(hex) {
    if (!Number.isFinite(hex)) return;
    this.scene.background = new THREE.Color(hex);
  }

  _clearSceneObjects() {
    disposeSplatMesh(this.state.streetMesh);
    disposeSplatMesh(this.state.fusedMesh);
    disposeSplatMesh(this.waterPhaseBMesh);
    this.waterPhaseBMesh = null;
    this.waterPhaseBPly = null;
    const seenGeoms = new Set();
    const seenMats = new Set();
    const seenTextures = new Set();
    for (const item of this.state.objects) {
      disposeSplatMesh(item.splatMesh);
      if (item.root.parent) item.root.parent.remove(item.root);
      disposeObjectTree(item.root, seenGeoms, seenMats);
    }
    for (const geom of seenGeoms) geom.dispose();
    for (const mat of seenMats) disposeMaterial(mat, seenTextures);
    this.callbacks.onInstancesChange?.(0);
    this.state.streetMesh = null;
    this.state.fusedMesh = null;
    this.state.fusedPly = null;
    this.state.fusedPromise = null;
    this.state.fusedLoading = false;
    this.state.objects = [];
    this.state.selectedId = null;
    this.hoveredId = null;
    this.selectedHelper.visible = false;
    this.hoverHelper.visible = false;
    this.lastTagKey = "";
    this.callbacks.onProjectedTag?.(null);
  }

  _emitObjects() {
    const promptCount = this.state.objects.filter(
      (o) => o.source === "prompt" || o.isInstance,
    ).length;
    this.callbacks.onInstancesChange?.(promptCount);
    this.callbacks.onObjectsChange?.(
      this.state.objects.map((o) => ({
        id: o.id,
        label: o.label,
        prompt: o.prompt || null,
        source: o.source || "auto",
        reconMode: o.reconMode || "unique",
        isInstance: Boolean(o.isInstance),
        depth_m: o.depth_m,
        display: o.display,
        hasSplat: Boolean(o.splat_file),
        splatLoading: Boolean(o.splatLoading),
        lengthFactor: o.lengthFactor,
        cutoutApplied: Boolean(o.cutoutApplied),
        hasMask: Boolean(o.hasMask),
        manifestSwayAmp: Number(o.manifestSwayAmp) || 0,
      })),
    );
  }

  _prepareMeshMaterials(root) {
    const maxAniso = this.renderer.capabilities.getMaxAnisotropy();
    root.traverse((node) => {
      if (!node.isMesh || !node.material) return;
      const base = Array.isArray(node.material)
        ? node.material[0]
        : node.material;
      const tex = base.map || null;
      if (tex) {
        tex.anisotropy = maxAniso;
        tex.needsUpdate = true;
      }
      const unlitMat = base.isMeshBasicMaterial
        ? base.clone()
        : new THREE.MeshBasicMaterial({
            map: tex,
            color: base.color ? base.color.clone() : new THREE.Color(0xffffff),
            side: THREE.DoubleSide,
            vertexColors: !tex && Boolean(node.geometry.attributes.color),
          });
      unlitMat.side = THREE.DoubleSide;
      const litMat = new THREE.MeshStandardMaterial({
        map: tex,
        color: base.color ? base.color.clone() : new THREE.Color(0xffffff),
        roughness: 0.72,
        metalness: 0.05,
        side: THREE.DoubleSide,
        vertexColors: !tex && Boolean(node.geometry.attributes.color),
      });
      node.userData.unlitMat = unlitMat;
      node.userData.litMat = litMat;
    });
  }

  _applyMode() {
    const showStreet =
      this.state.mode === "hybrid" || this.state.mode === "street";
    const showFused = this.state.mode === "fused";
    const showObjects =
      this.state.mode === "hybrid" || this.state.mode === "meshes";
    if (this.state.streetMesh) this.state.streetMesh.visible = showStreet;
    if (this.state.fusedMesh) this.state.fusedMesh.visible = showFused;
    for (const item of this.state.objects) {
      item.root.visible = showObjects && item.display === "mesh";
      if (item.splatMesh) {
        item.splatMesh.visible = showObjects && item.display === "splat";
      }
    }
    this._updateHelpers();
  }

  _applyShading() {
    const useUnlit = this.state.shading === "unlit" || this.state.wireframe;
    this.ambientLight.intensity = 0.55 * this.state.brightness;
    this.hemiLight.intensity = 1.35 * this.state.brightness;
    this.dirLight.intensity = 1.1 * this.state.brightness;
    this.fillLight.intensity = 0.45 * this.state.brightness;
    for (const item of this.state.objects) {
      item.root.traverse((node) => {
        if (!node.isMesh || !node.userData.unlitMat) return;
        const mat = useUnlit ? node.userData.unlitMat : node.userData.litMat;
        mat.wireframe = this.state.wireframe;
        if (useUnlit && mat.color) {
          mat.color.setScalar(this.state.brightness);
        }
        node.material = mat;
      });
    }
  }

  async _loadSplat(relPath, token, dynoFx = null) {
    const url = this.baseUrl + relPath;
    const opts = dynoFx
      ? { url, objectModifier: buildSplatEffectsModifier(dynoFx) }
      : { url };
    const mesh = new SplatMesh(opts);
    // OpenCV (x right, y down, z fwd) -> glTF Y-up (x right, y up, -z fwd).
    mesh.quaternion.set(1, 0, 0, 0);
    await mesh.initialized;
    if (this.disposed || token !== this.loadToken) {
      disposeSplatMesh(mesh);
      return null;
    }
    this.scene.add(mesh);
    return mesh;
  }

  async _loadInstances(instances, loader, token) {
    if (!Array.isArray(instances) || instances.length === 0) return;
    const heroCache = new Map();
    for (let instIdx = 0; instIdx < instances.length; instIdx += 1) {
      const entry = instances[instIdx];
      if (this.disposed || token !== this.loadToken) return;
      const heroPath = entry.hero_glb;
      if (!heroPath) continue;
      if (!heroCache.has(heroPath)) {
        try {
          const gltf = await loader.loadAsync(
            appendCacheBust(this.baseUrl + heroPath, Date.now()),
          );
          heroCache.set(heroPath, gltf.scene);
        } catch (err) {
          console.error(`Failed loading hero ${heroPath}:`, err);
          heroCache.set(heroPath, null);
        }
      }
      const heroRoot = heroCache.get(heroPath);
      if (!heroRoot) continue;
      try {
        const clone = heroRoot.clone(true);
        // Prepare materials after clone(): Three.js JSON-serializes userData during copy().
        this._prepareMeshMaterials(clone);
        const hasGlow = isLightPropType(entry.prompt || entry.label || "");
        const tintArr = Array.isArray(entry.tint_rgb) ? entry.tint_rgb : [1.0, 0.45, 0.18];
        const tintColor = new THREE.Color().setRGB(
          Number(tintArr[0]) || 1.0,
          Number(tintArr[1]) || 0.45,
          Number(tintArr[2]) || 0.18,
        );
        const glowMeshes = [];
        clone.traverse((node) => {
          if (!node.isMesh || !node.userData?.unlitMat || !node.userData?.litMat) return;
          const unlitMat = node.userData.unlitMat;
          const litMat = node.userData.litMat;
          if (hasGlow) {
            litMat.emissive = tintColor.clone();
            litMat.emissiveIntensity = 0.25;
            glowMeshes.push({
              node,
              unlitMat,
              litMat,
              baseUnlitColor: unlitMat.color.clone(),
              tintColor: tintColor.clone(),
            });
          }
          node.material =
            this.state.shading === "unlit" || this.state.wireframe ? unlitMat : litMat;
        });
        const group = new THREE.Group();
        const entryId = entry.id || "instance";
        group.name = entryId;
        const pos = entry.position_gltf || [0, 0, -20];
        const sc = entry.scale || [1, 1, 1];
        group.position.set(pos[0], pos[1], pos[2]);
        group.scale.set(sc[0], sc[1], sc[2]);
        group.rotation.y = Number(entry.rotation_y) || 0;
        group.add(clone);
        group.traverse((node) => {
          node.userData.hybridObjectId = entryId;
        });
        this.scene.add(group);
        const rawDisplay = entry.display ?? (entry.visible === false ? "off" : "mesh");
        const display = normalizeDisplayMode(rawDisplay, Boolean(entry.splat_file));
        const defSway = defaultSwayParams(instIdx);
        const manifestSwayAmp = Number(entry.sway_amp) || 0;
        const baseSwayAmp = manifestSwayAmp > 0 ? manifestSwayAmp : defSway.amp;
        const rawPhase = Number(entry.sway_phase);
        const swayPhase =
          Number.isFinite(rawPhase) && rawPhase !== 0 ? rawPhase : defSway.phase;
        this.state.objects.push({
          id: entryId,
          label: entry.label || "prop",
          prompt: entry.prompt || entry.label || "prop",
          source: entry.source || "prompt",
          reconMode: "instanced",
          isInstance: true,
          depth_m: Number(entry.depth_m) || 0,
          display,
          splat_file: entry.splat_file || null,
          splatMesh: null,
          splatPromise: null,
          splatLoading: false,
          frontMaxZ: 0,
          lengthFactor: 1.0,
          hasGlow,
          glowMeshes,
          manifestSwayAmp,
          baseSwayAmp,
          swayPhase,
          swayAmp: baseSwayAmp,
          cutoutApplied: Boolean(entry.cutout_applied),
          hasMask: Boolean(entry.mask_file),
          root: group,
          lengthRoot: null,
        });
      } catch (err) {
        console.error(`Failed instantiating ${entry.id || heroPath}:`, err);
      }
    }
  }

  async _ensureWaterPhaseB(relPly, token) {
    if (!relPly) return;
    if (this.waterPhaseBMesh && this.waterPhaseBPly === relPly) {
      this.waterPhaseBMesh.visible = true;
      return;
    }
    disposeSplatMesh(this.waterPhaseBMesh);
    this.waterPhaseBMesh = null;
    this.waterPhaseBPly = relPly;
    try {
      const mesh = await this._loadSplat(relPly, token, this.dynoFxB);
      if (mesh) this.waterPhaseBMesh = mesh;
    } catch (err) {
      console.error(`Failed loading ${relPly}:`, err);
    }
  }

  applyEffects(effects) {
    this.effects = effects || null;
    if (!effects) return;
    const cam = this.state.cameraMeta || {};
    const focal = Number(cam.focal_px) || 1000;
    const hw = Array.isArray(cam.image_hw) ? cam.image_hw : [1024, 1024];
    for (const fx of [this.dynoFxA, this.dynoFxB]) {
      fx.uFocalPx.value = focal;
      fx.uImageSize.value.set(Math.max(1, hw[1]), Math.max(1, hw[0]));
    }
    this.lightBoost = Math.max(
      0.1,
      Math.min(3.0, Number(effects.light_boost ?? 1.0) || 1.0),
    );
    this.raySpeed =
      effects.ray_speed != null && Number.isFinite(Number(effects.ray_speed))
        ? Math.max(0.0, Math.min(4.0, Number(effects.ray_speed)))
        : 1.0;
    this.lightFx.configure(effects.lights || [], this.lightBoost, this.raySpeed);
    this.waterFx.configureFlow(effects.water, this.baseUrl, [
      this.dynoFxA,
      this.dynoFxB,
    ]);
    this.waterFx.configureMist(effects.mist, cam);
    if (
      effects.water?.enabled &&
      effects.water?.preset === "waterfall_cascade" &&
      effects.water?.phase_b_ply
    ) {
      void this._ensureWaterPhaseB(effects.water.phase_b_ply, this.loadToken);
    } else if (this.waterPhaseBMesh) {
      this.waterPhaseBMesh.visible = false;
    }
  }

  setPlaying(playing) {
    this.playing = Boolean(playing);
  }

  setPlaceLightMode(enabled) {
    this.placingLight = Boolean(enabled);
    this.renderer.domElement.style.cursor = this.placingLight
      ? "crosshair"
      : "grab";
  }

  setSelectedLightId(id) {
    this.lightFx.setSelectedId(id);
  }

  stepAnimationTime(timeSec) {
    this.animTime = Math.max(0, Number(timeSec) || 0);
    this._updateEffectsFrame(0);
    this.renderer.render(this.scene, this.camera);
  }

  getCanvas() {
    return this.renderer.domElement;
  }

  getHomeCameraPose() {
    return {
      position: [0, 0, 0],
      target: [
        this.state.defaultTarget.x,
        this.state.defaultTarget.y,
        this.state.defaultTarget.z,
      ],
      fov: this.state.defaultFov,
    };
  }

  getCameraPose() {
    return {
      position: [
        this.camera.position.x,
        this.camera.position.y,
        this.camera.position.z,
      ],
      target: [
        this.controls.target.x,
        this.controls.target.y,
        this.controls.target.z,
      ],
      fov: this.camera.fov,
    };
  }

  applyCameraPose(pose) {
    if (!pose) return;
    if (Array.isArray(pose.position) && pose.position.length === 3) {
      this.camera.position.set(pose.position[0], pose.position[1], pose.position[2]);
    }
    if (Array.isArray(pose.target) && pose.target.length === 3) {
      this.controls.target.set(pose.target[0], pose.target[1], pose.target[2]);
    }
    if (Number.isFinite(pose.fov) && pose.fov > 0) {
      this.camera.fov = pose.fov;
      this.camera.updateProjectionMatrix();
    }
    this.camera.lookAt(this.controls.target);
    this.camera.updateMatrixWorld(true);
  }

  jumpToKeyframe(kf) {
    if (!kf) return;
    this.cameraPreview = null;
    this.cameraPreviewSampler = null;
    this.callbacks.onPreviewOverlayOpacity?.(null);
    this.callbacks.onCameraPreviewChange?.(false);
    this._startTween(kf.position, kf.target, kf.fov);
  }

  _clearCameraPathOverlay() {
    while (this.cameraPathGroup.children.length > 0) {
      const child = this.cameraPathGroup.children.pop();
      if (child.geometry) child.geometry.dispose();
      if (child.material) child.material.dispose();
    }
  }

  setCameraPathOverlay(cameraMotion, visible = true) {
    this.cameraPathMotion = cameraMotion || null;
    this.cameraPathVisible = Boolean(visible);
    this._clearCameraPathOverlay();
    const kfs = Array.isArray(cameraMotion?.keyframes)
      ? cameraMotion.keyframes
      : [];
    const show =
      this.cameraPathVisible &&
      cameraMotion?.mode === "custom_path" &&
      kfs.length > 0;
    this.cameraPathGroup.visible = show;
    if (!show) return;

    const accent = new THREE.Color(this.accentHex);
    if (kfs.length >= 2) {
      const pts = sampleCameraPathPositions(
        cameraMotion,
        this.getHomeCameraPose(),
        Math.max(64, kfs.length * 32),
      );
      const verts = new Float32Array(pts.length * 3);
      for (let i = 0; i < pts.length; i += 1) {
        verts[i * 3] = pts[i][0];
        verts[i * 3 + 1] = pts[i][1];
        verts[i * 3 + 2] = pts[i][2];
      }
      const lineGeom = new THREE.BufferGeometry();
      lineGeom.setAttribute("position", new THREE.BufferAttribute(verts, 3));
      const lineMat = new THREE.LineBasicMaterial({
        color: accent,
        transparent: true,
        opacity: 0.9,
        depthTest: false,
      });
      const line = new THREE.Line(lineGeom, lineMat);
      line.renderOrder = 22;
      this.cameraPathGroup.add(line);
    }

    const baseDist = Math.max(4, this.state.cameraMeta?.pivot_depth_m || 20);
    const radius = Math.max(0.08, Math.min(0.65, baseDist * 0.014));
    for (let i = 0; i < kfs.length; i += 1) {
      const kf = kfs[i];
      const sphereGeom = new THREE.SphereGeometry(radius, 12, 12);
      const sphereMat = new THREE.MeshBasicMaterial({
        color: i === 0 ? 0x34d399 : accent,
        depthTest: false,
        transparent: true,
        opacity: 0.95,
      });
      const marker = new THREE.Mesh(sphereGeom, sphereMat);
      marker.position.set(kf.position[0], kf.position[1], kf.position[2]);
      marker.renderOrder = 23;
      this.cameraPathGroup.add(marker);
    }
  }

  setCameraPreview(cameraMotion, enabled, motionDurationSec = 6) {
    this.tween = null;
    if (enabled && cameraMotion) {
      const wasPreviewing = Boolean(this.cameraPreview);
      const dur = Math.max(0.5, Number(motionDurationSec) || this.previewMotionDurationSec || 6);
      this.previewMotionDurationSec = dur;
      this.cameraPreview = cameraMotion;
      this.cameraPreviewSampler = createCameraMotionSampler(
        cameraMotion,
        this.getHomeCameraPose(),
        dur,
      );
      if (!wasPreviewing) {
        this.animTime = 0;
      } else {
        const total = this.cameraPreviewSampler.timeline.totalDurationSec;
        this.animTime = ((this.animTime % total) + total) % total;
      }
      if (!this.playing) {
        this.playing = true;
      }
    } else {
      this.cameraPreview = null;
      this.cameraPreviewSampler = null;
      this.callbacks.onPreviewOverlayOpacity?.(null);
    }
  }

  beginOfflineExport(width, height, opts = {}) {
    if (this.offlineExportState) return;
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
    const size = new THREE.Vector2();
    this.renderer.getSize(size);
    this.offlineExportState = {
      paused: this.paused,
      playing: this.playing,
      animTime: this.animTime,
      cameraPreview: this.cameraPreview,
      cameraPreviewSampler: this.cameraPreviewSampler,
      exportLoopDurationOverride: this.exportLoopDurationOverride,
      cameraPose: this.getCameraPose(),
      aspect: this.camera.aspect,
      pixelRatio: this.renderer.getPixelRatio(),
      sizeW: size.x,
      sizeH: size.y,
      sparkAutoUpdate: this.spark.autoUpdate,
      sparkMinSort: this.spark.minSortIntervalMs,
      sparkReadPause: this.spark.readPause,
      sparkSortPause: this.spark.sortPause,
      sparkSortDelay: this.spark.sortDelay,
      selectedHelperVisible: this.selectedHelper.visible,
      hoverHelperVisible: this.hoverHelper.visible,
      pathGroupVisible: this.cameraPathGroup.visible,
    };

    this.tween = null;
    this.cameraPreview = null;
    this.cameraPreviewSampler = null;
    this.exportLoopDurationOverride =
      Number.isFinite(opts?.loopDurationSec) && opts.loopDurationSec > 0
        ? Number(opts.loopDurationSec)
        : null;
    this.callbacks.onPreviewOverlayOpacity?.(null);
    this.playing = false;
    this.selectedHelper.visible = false;
    this.hoverHelper.visible = false;
    this.cameraPathGroup.visible = false;
    this.lightFx.setSelectRingHidden(true);

    this.renderer.setPixelRatio(1);
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();

    this.spark.autoUpdate = false;
    this.spark.minSortIntervalMs = 0;
    this.spark.readPause = 0;
    this.spark.sortPause = 0;
    this.spark.sortDelay = 0;
  }

  async renderOfflineFrame(timeSec, cameraPose) {
    if (cameraPose) {
      this.applyCameraPose(cameraPose);
    }
    this.animTime = Math.max(0, Number(timeSec) || 0);
    this._updateEffectsFrame(0);

    // Wait briefly if a background Spark sort is still finishing so update()
    // runs cleanly for this exact frame pose.
    const waitStart = performance.now();
    while (this.spark.sorting && performance.now() - waitStart < 500) {
      await new Promise((resolve) => setTimeout(resolve, 4));
    }
    await this.spark.update({ scene: this.scene, camera: this.camera });
    this.renderer.render(this.scene, this.camera);
  }

  endOfflineExport() {
    const saved = this.offlineExportState;
    if (!saved) return;
    this.offlineExportState = null;

    this.spark.autoUpdate = saved.sparkAutoUpdate;
    this.spark.minSortIntervalMs = saved.sparkMinSort;
    this.spark.readPause = saved.sparkReadPause;
    this.spark.sortPause = saved.sparkSortPause;
    this.spark.sortDelay = saved.sparkSortDelay;

    this.renderer.setPixelRatio(saved.pixelRatio);
    this.renderer.setSize(saved.sizeW, saved.sizeH, false);
    this.camera.aspect = saved.aspect;
    this.applyCameraPose(saved.cameraPose);
    this._handleResize();

    this.selectedHelper.visible = saved.selectedHelperVisible;
    this.hoverHelper.visible = saved.hoverHelperVisible;
    this.cameraPathGroup.visible = saved.pathGroupVisible;
    this.lightFx.setSelectRingHidden(false);

    this.playing = saved.playing;
    this.animTime = saved.animTime;
    this.cameraPreview = saved.cameraPreview;
    this.cameraPreviewSampler = saved.cameraPreviewSampler;
    this.exportLoopDurationOverride = saved.exportLoopDurationOverride;
    this.paused = saved.paused;
    if (!this.paused && !this.disposed) {
      this.lastFpsTime = performance.now();
      this.frames = 0;
      this._startLoop();
    }
  }

  async loadScene(sceneUrl) {
    const token = ++this.loadToken;
    this._clearSceneObjects();
    this.baseUrl = sceneUrl.slice(0, sceneUrl.lastIndexOf("/") + 1);
    this.callbacks.onStatus?.("Loading hybrid manifest…", false);
    this.callbacks.onLoading?.(true);
    try {
      const resp = await fetch(sceneUrl, { cache: "no-store" });
      if (!resp.ok) {
        const hint =
          resp.status === 404
            ? " (job may have expired or server restarted — regenerate the scene)"
            : "";
        throw new Error(`HTTP ${resp.status} loading ${sceneUrl}${hint}`);
      }
      const manifest = await resp.json();
      if (this.disposed || token !== this.loadToken) return;

      const cam = manifest.camera || {};
      this.state.defaultFov = Number(cam.fov_y_deg) || 45;
      const pivotZ = Number(cam.pivot_depth_m) || 20;
      this.state.defaultTarget.set(0, 0, -pivotZ);
      this.state.cameraMeta = {
        fov_y_deg: Number(cam.fov_y_deg) || 45,
        focal_px: Number(cam.focal_px) || null,
        image_hw: Array.isArray(cam.image_hw) ? cam.image_hw : null,
        pivot_depth_m: pivotZ,
        hasFused: Boolean(manifest.fused_ply),
        streetSplats: Number(manifest.street_splats) || null,
        streetHasBackup: Boolean(manifest.street_has_backup),
        streetRev: Number(manifest.street_rev) || 0,
      };
      this.callbacks.onCameraMeta?.(this.state.cameraMeta);
      this.resetCamera();

      this.state.fusedPly = manifest.fused_ply || null;

      if (manifest.street_ply) {
        this.callbacks.onStatus?.(`Loading ${manifest.street_ply}…`, false);
        const streetRel = appendCacheBust(
          manifest.street_ply,
          manifest.street_rev || null,
        );
        const streetMesh = await this._loadSplat(
          streetRel,
          token,
          this.dynoFxA,
        );
        if (this.disposed || token !== this.loadToken) return;
        this.state.streetMesh = streetMesh;
      }

      const loader = new GLTFLoader();
      const objs = Array.isArray(manifest.objects) ? manifest.objects : [];
      for (let objIdx = 0; objIdx < objs.length; objIdx += 1) {
        const entry = objs[objIdx];
        if (this.disposed || token !== this.loadToken) return;
        try {
          this.callbacks.onStatus?.(`Loading mesh ${entry.id}…`, false);
          const gltf = await loader.loadAsync(
            appendCacheBust(
              this.baseUrl + entry.glb_file,
              manifest.street_rev || null,
            ),
          );
          if (this.disposed || token !== this.loadToken) {
            const geoms = new Set();
            const mats = new Set();
            disposeObjectTree(gltf.scene, geoms, mats);
            for (const g of geoms) g.dispose();
            for (const m of mats) disposeMaterial(m);
            return;
          }
          const meshRoot = gltf.scene;
          meshRoot.traverse((node) => {
            node.userData.hybridObjectId = entry.id;
          });
          this._prepareMeshMaterials(meshRoot);
          const box = new THREE.Box3().setFromObject(meshRoot);
          const frontMaxZ = Number.isFinite(box.max.z) ? box.max.z : 0;
          const hanging = isHangingSwayType(entry.prompt || entry.label || "");
          const hasBounds = !box.isEmpty();
          const pivotX = hasBounds ? (box.min.x + box.max.x) * 0.5 : 0;
          const pivotY = hasBounds ? (hanging ? box.max.y : box.min.y) : 0;
          const pivotZ = hasBounds ? (box.min.z + box.max.z) * 0.5 : 0;
          const swayGroup = new THREE.Group();
          swayGroup.name = entry.id || "object";
          swayGroup.position.set(pivotX, pivotY, pivotZ);
          swayGroup.userData.hybridObjectId = entry.id;
          const pivotOffset = new THREE.Group();
          pivotOffset.position.set(-pivotX, -pivotY, -pivotZ);
          pivotOffset.add(meshRoot);
          swayGroup.add(pivotOffset);
          const rawDisplay =
            entry.display ?? (entry.visible === false ? "off" : "mesh");
          const display = normalizeDisplayMode(
            rawDisplay,
            Boolean(entry.splat_file),
          );
          this.scene.add(swayGroup);
          const defSway = defaultSwayParams(objIdx);
          const manifestSwayAmp = Number(entry.sway_amp) || 0;
          const baseSwayAmp =
            manifestSwayAmp > 0 ? manifestSwayAmp : defSway.amp;
          const rawPhase = Number(entry.sway_phase);
          const swayPhase =
            Number.isFinite(rawPhase) && rawPhase !== 0
              ? rawPhase
              : defSway.phase;
          this.state.objects.push({
            id: entry.id,
            label: entry.label || "object",
            prompt: entry.prompt || null,
            source: entry.source || "auto",
            reconMode: entry.recon_mode || "unique",
            isInstance: false,
            depth_m: Number(entry.depth_m) || 0,
            display,
            splat_file: entry.splat_file || null,
            splatMesh: null,
            splatPromise: null,
            splatLoading: false,
            frontMaxZ,
            lengthFactor: 1.0,
            hasGlow: false,
            manifestSwayAmp,
            baseSwayAmp,
            swayPhase,
            swayAmp: baseSwayAmp,
            cutoutApplied: Boolean(entry.cutout_applied),
            hasMask: Boolean(entry.mask_file),
            root: swayGroup,
            lengthRoot: meshRoot,
          });
        } catch (err) {
          console.error(`Failed loading ${entry.glb_file}:`, err);
        }
      }
      if (this.state.objects.length > 0) {
        this._emitObjects();
      }
      if (Array.isArray(manifest.instances) && manifest.instances.length > 0) {
        this.callbacks.onStatus?.("Loading instanced 3D props…", false);
        await this._loadInstances(manifest.instances, loader, token);
        if (this.disposed || token !== this.loadToken) return;
      }
      // Load optional hybrid/effects.json automatically
      try {
        const fxResp = await fetch(`${this.baseUrl}effects.json`, {
          cache: "no-store",
        });
        if (fxResp.ok && !this.disposed && token === this.loadToken) {
          const fxJson = await fxResp.json();
          this.applyEffects(fxJson);
          this.callbacks.onEffectsLoaded?.(fxJson);
        }
      } catch {
        // Optional effects.json absent.
      }
      this._applyMode();
      this._applyShading();
      this._emitObjects();
      this.callbacks.onStatus?.(
        `Ready — ${this.state.objects.length} GLB mesh(es) + 3DGS street`,
        false,
      );
    } catch (err) {
      if (this.disposed || token !== this.loadToken) return;
      console.error(err);
      this.callbacks.onStatus?.(`Error: ${err.message}`, true);
    } finally {
      if (!this.disposed && token === this.loadToken) {
        this.callbacks.onLoading?.(false);
      }
    }
  }

  async _ensureFusedLoaded() {
    if (this.state.fusedMesh || !this.state.fusedPly) return;
    const token = this.loadToken;
    if (!this.state.fusedPromise) {
      this.state.fusedLoading = true;
      this.callbacks.onStatus?.(`Loading ${this.state.fusedPly}…`, false);
      this.state.fusedPromise = this._loadSplat(
        this.state.fusedPly,
        token,
        this.dynoFxA,
      )
        .then((mesh) => {
          if (!mesh) return;
          this.state.fusedMesh = mesh;
          this._applyMode();
          this.callbacks.onStatus?.(
            `Ready — ${this.state.objects.length} GLB mesh(es) + Fused 3DGS`,
            false,
          );
        })
        .catch((err) => {
          this.state.fusedPromise = null;
          console.error(`Failed loading ${this.state.fusedPly}:`, err);
          this.callbacks.onStatus?.(`Error: ${err.message}`, true);
        })
        .finally(() => {
          this.state.fusedLoading = false;
        });
    }
    await this.state.fusedPromise;
  }

  async _ensureObjectSplatLoaded(item) {
    if (item.splatMesh || !item.splat_file) return;
    const token = this.loadToken;
    if (!item.splatPromise) {
      item.splatLoading = true;
      this._emitObjects();
      this.callbacks.onStatus?.(`Loading ${item.id} splats…`, false);
      item.splatPromise = this._loadSplat(item.splat_file, token)
        .then((mesh) => {
          if (!mesh) return;
          item.splatMesh = mesh;
          this._applyMode();
          this.callbacks.onStatus?.(
            `Ready — ${this.state.objects.length} GLB mesh(es) + 3DGS street`,
            false,
          );
        })
        .catch((err) => {
          item.splatPromise = null;
          console.error(`Failed loading ${item.splat_file}:`, err);
          this.callbacks.onStatus?.(`Error: ${err.message}`, true);
        })
        .finally(() => {
          item.splatLoading = false;
          this._emitObjects();
        });
    }
    await item.splatPromise;
  }

  setViewMode(mode) {
    if (!["hybrid", "meshes", "street", "fused"].includes(mode)) return;
    this.state.mode = mode;
    this._applyMode();
    if (mode === "fused") {
      void this._ensureFusedLoaded();
    }
  }

  setShading(shading) {
    this.state.shading = shading === "lit" ? "lit" : "unlit";
    this._applyShading();
  }

  setWireframe(enabled) {
    this.state.wireframe = Boolean(enabled);
    this._applyShading();
  }

  setBrightness(value) {
    const next = Number(value);
    if (!Number.isFinite(next)) return;
    this.state.brightness = Math.max(0.2, Math.min(2.5, next));
    this._applyShading();
  }

  selectObject(id) {
    this.state.selectedId = id || null;
    this.lastTagKey = "";
    this._updateHelpers();
  }

  setObjectDisplay(id, mode) {
    const item = this.state.objects.find((o) => o.id === id);
    if (!item) return {};
    const next = normalizeDisplayMode(mode, Boolean(item.splat_file));
    item.display = next;
    this._applyMode();
    this._emitObjects();
    if (next === "splat") {
      void this._ensureObjectSplatLoaded(item);
    }
    return { [item.id]: next };
  }

  setPromptGroupDisplay(promptKey, mode) {
    const normKey = String(promptKey || "").trim().toLowerCase();
    const updates = {};
    for (const item of this.state.objects) {
      const isPrompt = item.source === "prompt" || Boolean(item.isInstance);
      const itemKey = String(item.prompt || item.label || "").trim().toLowerCase();
      if (!isPrompt || itemKey !== normKey) continue;
      const next = normalizeDisplayMode(mode, Boolean(item.splat_file));
      item.display = next;
      updates[item.id] = next;
      if (next === "splat") {
        void this._ensureObjectSplatLoaded(item);
      }
    }
    if (Object.keys(updates).length > 0) {
      this._applyMode();
      this._emitObjects();
    }
    return updates;
  }

  setAllObjectsDisplay(mode) {
    const updates = {};
    for (const item of this.state.objects) {
      const next = normalizeDisplayMode(mode, Boolean(item.splat_file));
      item.display = next;
      updates[item.id] = next;
      if (next === "splat") {
        void this._ensureObjectSplatLoaded(item);
      }
    }
    this._applyMode();
    this._emitObjects();
    return updates;
  }

  setObjectLength(id, factor) {
    const item = this.state.objects.find((o) => o.id === id);
    if (!item) return;
    const next = Math.max(0.5, Math.min(2.5, Number(factor) || 1));
    item.lengthFactor = next;
    const target = item.lengthRoot || item.root;
    target.scale.z = next;
    target.position.z = computeFrontAnchoredZ(item.frontMaxZ, next);
    this._updateHelpers();
    this._emitObjects();
  }

  resetAllLengths() {
    for (const item of this.state.objects) {
      if (item.isInstance) continue;
      item.lengthFactor = 1.0;
      const target = item.lengthRoot || item.root;
      target.scale.z = 1.0;
      target.position.z = 0;
    }
    this._updateHelpers();
    this._emitObjects();
  }

  _startTween(toPos, toTarget, toFov = null) {
    this.tween = {
      startTime: performance.now(),
      fromPos: this.camera.position.clone(),
      fromTarget: this.controls.target.clone(),
      fromFov: this.camera.fov,
      toPos: new THREE.Vector3(toPos[0], toPos[1], toPos[2]),
      toTarget: new THREE.Vector3(toTarget[0], toTarget[1], toTarget[2]),
      toFov: Number.isFinite(toFov) ? toFov : null,
    };
  }

  focusObject(id) {
    const targetId = id || this.state.selectedId;
    const item = this.state.objects.find((o) => o.id === targetId);
    if (!item) return;
    this.tempBox.setFromObject(item.root);
    if (this.tempBox.isEmpty()) return;
    const pose = computeFlyToCameraPose(
      [this.tempBox.min.x, this.tempBox.min.y, this.tempBox.min.z],
      [this.tempBox.max.x, this.tempBox.max.y, this.tempBox.max.z],
      this.camera.fov,
    );
    this.selectObject(item.id);
    this.callbacks.onSelect?.(item.id);
    this._startTween(pose.position, pose.target);
  }

  setCameraPreset(preset) {
    if (preset === "reset") {
      this.resetCamera();
      return;
    }
    const target = this.controls.target.clone();
    const dist = Math.max(this.camera.position.distanceTo(target), 6);
    if (preset === "front") {
      this._startTween([target.x, target.y, target.z + dist], [target.x, target.y, target.z]);
    } else if (preset === "top") {
      this._startTween([target.x, target.y + dist, target.z + 0.01], [target.x, target.y, target.z]);
    } else if (preset === "side") {
      this._startTween([target.x + dist, target.y, target.z], [target.x, target.y, target.z]);
    }
  }

  resetCamera() {
    this.tween = null;
    this.camera.fov = this.state.defaultFov;
    this.camera.position.set(0, 0, 0);
    this.controls.target.copy(this.state.defaultTarget);
    this.camera.updateProjectionMatrix();
    this.controls.update();
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this.loadToken += 1;
    this.tween = null;
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
    this.resizeObserver?.disconnect();
    const dom = this.renderer.domElement;
    dom.removeEventListener("pointerdown", this._onPointerDown);
    dom.removeEventListener("pointerup", this._onPointerUp);
    dom.removeEventListener("pointermove", this._onPointerMove);
    dom.removeEventListener("pointerleave", this._onPointerLeave);
    this._clearSceneObjects();
    this.selectedHelper.geometry?.dispose?.();
    this.selectedHelper.material?.dispose?.();
    this.hoverHelper.geometry?.dispose?.();
    this.hoverHelper.material?.dispose?.();
    this._clearCameraPathOverlay();
    if (this.cameraPathGroup?.parent) {
      this.cameraPathGroup.parent.remove(this.cameraPathGroup);
    }
    this.lightFx?.dispose?.();
    this.waterFx?.dispose?.();
    this.dynoFxA?.dispose?.();
    this.dynoFxB?.dispose?.();
    if (this.spark?.parent) this.spark.parent.remove(this.spark);
    this.controls.dispose();
    this.renderer.dispose();
    if (dom.parentElement === this.container) {
      this.container.removeChild(dom);
    }
  }
}
