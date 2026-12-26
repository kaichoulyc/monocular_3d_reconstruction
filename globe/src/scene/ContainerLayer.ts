import * as THREE from "three";
import { computePhotoFovYDeg, type Glp1Data } from "../data/glp1";
import { GLOBE_THEME } from "./theme";

export const MAX_CONTAINER_PHOTOS = 12;

export interface GridSlot {
  index: number;
  row: number;
  col: number;
  ndcX: number;
  ndcY: number;
  widthNdc: number;
  heightNdc: number;
}

export interface ContainerFrameRect {
  leftPct: number;
  topPct: number;
  widthPct: number;
  heightPct: number;
  ndcCenterX: number;
  ndcCenterY: number;
  widthNdc: number;
  heightNdc: number;
}

export interface ContainerUniformParams {
  timeSec: number;
  openProgress: number;
  mergeProgress: number;
  dimOthersIndex: number;
  dimOthersAmount: number;
  targetPinWorld: THREE.Vector3;
  viewportHeight: number;
  backdropOpacity?: number;
}

const BACKDROP_VERTEX_SHADER = /* glsl */ `
  precision highp float;

  varying vec2 vUv;

  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`;

const BACKDROP_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  uniform vec3 uColor;
  uniform float uOpacity;
  uniform vec2 uPlaneSize;
  uniform float uCornerRadius;

  varying vec2 vUv;

  void main() {
    vec2 halfSize = max(uPlaneSize * 0.5, vec2(0.001));
    float r = clamp(uCornerRadius, 0.0, min(halfSize.x, halfSize.y) * 0.45);
    vec2 p = (vUv - vec2(0.5)) * uPlaneSize;
    vec2 q = abs(p) - halfSize + vec2(r);
    float dist = length(max(q, vec2(0.0))) + min(max(q.x, q.y), 0.0) - r;

    float aa = max(min(halfSize.x, halfSize.y) * 0.006, 0.002);
    float mask = 1.0 - smoothstep(-aa, aa, dist);
    float sheen = 0.045 * smoothstep(0.35, 1.0, vUv.y);
    float alpha = mask * clamp(uOpacity, 0.0, 1.0);
    if (alpha <= 0.004) {
      discard;
    }

    gl_FragColor = vec4(
      uColor + vec3(sheen * 0.9, sheen * 0.72, sheen * 0.45),
      alpha
    );
  }
`;

const CONTAINER_VERTEX_SHADER = /* glsl */ `
  precision highp float;

  const float PI = 3.14159265359;
  const float TWO_PI = 6.28318530718;
  const int MAX_PHOTOS = 12;

  attribute vec3 aLocalPos;
  attribute vec3 aColor;
  attribute float aEdge;
  attribute float aSeed;
  attribute float aPhotoIndex;
  attribute float aCellIndex;

  uniform vec3 uCellCenter[MAX_PHOTOS];
  uniform float uCellScale[MAX_PHOTOS];
  uniform vec3 uCamRight;
  uniform vec3 uCamUp;
  uniform vec3 uCamForward;

  uniform float uTimeSec;
  uniform float uOpenProgress;
  uniform float uMergeProgress;
  uniform float uHoverIndex;
  uniform vec2 uHoverTilt;
  uniform float uDimOthersIndex;
  uniform float uDimOthersAmount;
  uniform vec3 uTargetPinWorld;
  uniform float uViewportHeight;
  uniform float uPhotoCount;

  varying vec3 vColor;
  varying float vAlpha;
  varying float vGlow;

  mat2 rot2(float a) {
    float c = cos(a);
    float s = sin(a);
    return mat2(c, -s, s, c);
  }

  vec3 getCellCenter(int idx) {
    for (int i = 0; i < MAX_PHOTOS; i++) {
      if (i == idx) {
        return uCellCenter[i];
      }
    }
    return vec3(0.0);
  }

  float getCellScale(int idx) {
    for (int i = 0; i < MAX_PHOTOS; i++) {
      if (i == idx) {
        return uCellScale[i];
      }
    }
    return 1.0;
  }

  void main() {
    int cellIdx = int(clamp(aCellIndex + 0.5, 0.0, float(MAX_PHOTOS - 1)));
    vec3 cellCenter = getCellCenter(cellIdx);
    float cellScale = getCellScale(cellIdx);

    float photoCountSafe = max(uPhotoCount, 1.0);
    float photoFrac = aPhotoIndex / photoCountSafe;

    // Gentle synchronized living shift (+/- 3 deg) with soft phase offset.
    float phase = uTimeSec * 0.85 + aPhotoIndex * 0.34;
    float livingYaw = sin(phase) * radians(3.0);
    float livingPitch = cos(phase * 0.76 + 0.6) * radians(2.4);

    // Subtle per-card hover tilt (+/- 10 deg) and pop.
    float isHovered = 1.0 - step(0.5, abs(aPhotoIndex - uHoverIndex));
    float hoverYaw = isHovered * uHoverTilt.x * radians(10.0);
    float hoverPitch = isHovered * uHoverTilt.y * radians(10.0);
    float hoverScale = 1.0 + isHovered * 0.045;

    // Staggered bloom-in when the container opens or full cloud collapses in.
    float openDelay = photoFrac * 0.24;
    float openLocal = clamp(
      (uOpenProgress - openDelay) / max(1.0 - openDelay, 0.001),
      0.0,
      1.0
    );
    float openEase = openLocal * openLocal * (3.0 - 2.0 * openLocal);
    float openScale = mix(0.84, 1.0, openEase);

    vec3 local = aLocalPos;
    float yaw = livingYaw + hoverYaw;
    float pitch = livingPitch + hoverPitch;

    // Subtle edge-weighted depth breathing while open.
    float breath = sin(uTimeSec * 1.15 + aSeed * TWO_PI) * 0.008 * aEdge;
    local.z += breath * (1.0 - uMergeProgress);

    local.xz = rot2(yaw) * local.xz;
    local.yz = rot2(pitch) * local.yz;
    local *= cellScale * hoverScale * openScale;

    vec3 worldPos = cellCenter
      + uCamRight * local.x
      + uCamUp * local.y
      - uCamForward * local.z;

    // Base color & alpha in open state.
    vec3 color = aColor;
    float alpha = openEase;
    float glow = aEdge * 0.28 + isHovered * 0.25;

    // Gently boost hovered cloud readability.
    color = mix(color, min(color * 1.14 + vec3(0.05, 0.04, 0.02), vec3(1.0)), isHovered * 0.65);

    // Optional dimming of sibling mini clouds during Level 3 transition.
    if (uDimOthersIndex >= -0.5) {
      float isOther = step(0.5, abs(aPhotoIndex - uDimOthersIndex));
      alpha *= mix(1.0, 1.0 - clamp(uDimOthersAmount, 0.0, 1.0), isOther);
    }

    // 3-phase compact orbital swirl -> warm champagne -> amber funnel onto pin.
    float mergeP = clamp(uMergeProgress, 0.0, 1.0);
    if (mergeP > 0.0001) {
      // Phase 1: staggered wave release driven by photo index, radius, and seed.
      float radial = clamp(length(aLocalPos.xy) * 1.35, 0.0, 1.0);
      float releaseStart = mix(
        0.0,
        0.32,
        photoFrac * 0.42 + (1.0 - radial) * 0.26 + aSeed * 0.32
      );
      float localT = clamp(
        (mergeP - releaseStart) / max(1.0 - releaseStart, 0.001),
        0.0,
        1.0
      );

      // Build stable orthonormal tangent frame around pin normal.
      float pinLen = length(uTargetPinWorld);
      vec3 pinAxis = pinLen > 1e-4 ? (uTargetPinWorld / pinLen) : vec3(0.0, 0.0, 1.0);
      vec3 refUp = abs(pinAxis.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
      vec3 tangentU = normalize(cross(refUp, pinAxis));
      vec3 tangentV = cross(pinAxis, tangentU);

      // Smooth anchor convergence onto exact uTargetPinWorld.
      float easeT = smoothstep(0.0, 1.0, localT);
      float safeT = max(localT, 1e-6);
      float pullT = mix(easeT, localT > 0.0 ? pow(safeT, 1.55) : 0.0, 0.55);
      vec3 rel = worldPos - uTargetPinWorld;

      // Envelope that peaks mid-flight and strictly hits 0 at localT == 1.
      float swirlBell = sin(localT * PI);

      // Express relative offset in pin tangent frame.
      float rU = dot(rel, tangentU);
      float rV = dot(rel, tangentV);
      float rN = dot(rel, pinAxis);

      // Phase 2: compact orbital vortex rotation around pin axis.
      float swirlTurns = mix(0.65, 1.15, aSeed) * TWO_PI * 0.65;
      float swirlEase = localT > 0.0 ? pow(safeT, 0.88) : 0.0;
      float swirlAngle = swirlTurns * swirlEase + photoFrac * 0.85 * swirlBell;
      vec2 spun = rot2(swirlAngle) * vec2(rU, rV);

      // Expand into a tight graceful ribbon mid-flight, then funnel in.
      float ringRadius = mix(0.06, 0.17, aSeed) * swirlBell * (0.45 + 0.55 * (1.0 - localT));
      float ringPhase = aSeed * TWO_PI + aPhotoIndex * 0.52 + localT * 3.8;
      vec2 ringOffset = vec2(cos(ringPhase), sin(ringPhase)) * ringRadius;

      // Deterministic curl-like micro-turbulence.
      float turbFreq = 3.2 + aSeed * 2.4;
      float turbX = sin(localT * turbFreq * PI + aLocalPos.y * 5.0 + aSeed * 11.0);
      float turbY = cos(localT * (turbFreq + 0.7) * PI + aLocalPos.x * 5.0 + aPhotoIndex * 1.7);
      vec2 turb = vec2(turbX, turbY) * 0.025 * swirlBell * (1.0 - localT);

      // Gentle lift just above the globe surface before funneling onto the pin.
      float liftHeight = mix(0.06, 0.19, aSeed) * swirlBell;
      vec2 funnelPlane = spun * (1.0 - pullT) + ringOffset + turb;
      float normalHeight = rN * (1.0 - pullT) + liftHeight;

      worldPos = uTargetPinWorld
        + tangentU * funnelPlane.x
        + tangentV * funnelPlane.y
        + pinAxis * normalHeight;

      // Mid-flight desaturation: photo color -> warm champagne (#f7d399) -> amber-gold (#e0a458).
      vec3 flightHighlight = vec3(0.969, 0.827, 0.600);
      vec3 flightAmber = vec3(0.878, 0.643, 0.345);
      vec3 flightTint = mix(flightHighlight, flightAmber, clamp(localT * 1.15 - 0.15, 0.0, 1.0));
      float tintMix = clamp(swirlBell * 0.92 + smoothstep(0.55, 0.95, localT) * 0.85, 0.0, 1.0);
      color = mix(color, flightTint, tintMix);

      // Enhance luminous trail energy, then avoid harsh blowout at the exact pin point.
      glow = mix(glow, 1.0, swirlBell * 0.75 + localT * 0.45);
      float tipFade = 1.0 - smoothstep(0.93, 1.0, mergeP);
      float sparkAlpha = mix(0.95, 0.34, smoothstep(0.75, 1.0, localT));
      alpha *= mix(1.0, sparkAlpha, smoothstep(0.1, 0.6, localT)) * mix(1.0, tipFade, step(0.92, mergeP));

      // Hard safety guarantee: collapse exactly to uTargetPinWorld when mergeP == 1.
      if (mergeP >= 0.9999) {
        worldPos = uTargetPinWorld;
      }
    }

    vec4 mvPos = modelViewMatrix * vec4(worldPos, 1.0);
    gl_Position = projectionMatrix * mvPos;

    float vpScale = max(uViewportHeight / 1080.0, 0.35);
    float dist = max(-mvPos.z, 0.25);
    float baseSize = mix(2.8, 4.1, aEdge) + isHovered * 0.55;
    float flightBoost = mergeP > 0.0001 ? sin(mergeP * PI) * 0.45 : 0.0;
    float pointPx = (baseSize + flightBoost) * vpScale * (1.8 / dist);
    gl_PointSize = clamp(pointPx, 1.4 * vpScale, 12.0 * vpScale);

    vColor = color;
    vAlpha = clamp(alpha, 0.0, 1.0);
    vGlow = clamp(glow, 0.0, 1.0);
  }
`;

const CONTAINER_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  varying vec3 vColor;
  varying float vAlpha;
  varying float vGlow;

  void main() {
    vec2 centered = gl_PointCoord - vec2(0.5);
    float dist = length(centered);
    if (dist > 0.5) {
      discard;
    }

    float disc = 1.0 - smoothstep(0.14, 0.5, dist);
    float core = 1.0 - smoothstep(0.0, 0.28, dist);
    vec3 color = vColor + vec3(0.14, 0.10, 0.05) * core * vGlow;
    float alpha = disc * vAlpha;
    if (alpha <= 0.004) {
      discard;
    }

    gl_FragColor = vec4(color, alpha);
  }
`;

interface NormalizedCloudMeta {
  aspect: number;
  halfW: number;
  halfH: number;
  centerDepth: number;
  normScale: number;
}

function resolveColumns(photoCount: number, aspect: number): number {
  if (photoCount >= 10) {
    if (aspect >= 1.15) {
      return 4;
    }
    return aspect >= 0.75 ? 3 : 2;
  }
  if (photoCount >= 5) {
    return aspect >= 0.75 ? 3 : 2;
  }
  if (photoCount === 1) {
    return 1;
  }
  if (photoCount === 2) {
    return aspect >= 0.75 ? 2 : 1;
  }
  if (photoCount === 3) {
    return aspect >= 1.25 ? 3 : 2;
  }
  return 2;
}

/**
 * Computes non-overlapping, horizontally and vertically centered NDC slots
 * inside [-0.85, 0.85] for 1..12 mini clouds across desktop and mobile aspects.
 */
export function computeAdaptiveGrid(
  photoCount: number,
  viewportAspect: number,
): GridSlot[] {
  if (photoCount === 0) {
    return [];
  }
  if (
    !Number.isInteger(photoCount) ||
    photoCount < 0 ||
    photoCount > MAX_CONTAINER_PHOTOS
  ) {
    throw new RangeError(
      `computeAdaptiveGrid expects an integer photoCount in 0..${MAX_CONTAINER_PHOTOS}, got ${photoCount}.`,
    );
  }

  const aspect =
    Number.isFinite(viewportAspect) && viewportAspect > 0
      ? viewportAspect
      : 16 / 9;
  const cols = resolveColumns(photoCount, aspect);
  const rows = Math.ceil(photoCount / cols);

  const halfSpanX = 0.8;
  const halfSpanY = 0.8;
  const gapX =
    cols > 1 ? Math.min(0.06, (halfSpanX * 2 * 0.14) / (cols - 1)) : 0;
  const gapY =
    rows > 1 ? Math.min(0.07, (halfSpanY * 2 * 0.16) / (rows - 1)) : 0;

  const maxCellW = (halfSpanX * 2 - gapX * (cols - 1)) / cols;
  const maxCellH = (halfSpanY * 2 - gapY * (rows - 1)) / rows;

  const targetScreenAspect = 4 / 3;
  let cellH = maxCellH;
  let cellW = cellH * (targetScreenAspect / aspect);
  if (cellW > maxCellW) {
    cellW = maxCellW;
    cellH = cellW * (aspect / targetScreenAspect);
  }

  const totalH = rows * cellH + (rows - 1) * gapY;
  const startY = totalH * 0.5 - cellH * 0.5;
  const slots: GridSlot[] = [];

  for (let r = 0; r < rows; r++) {
    const rowCount = r === rows - 1 ? photoCount - r * cols : cols;
    const rowW = rowCount * cellW + (rowCount - 1) * gapX;
    const rowStartX = -rowW * 0.5 + cellW * 0.5;
    const ndcY = startY - r * (cellH + gapY);

    for (let c = 0; c < rowCount; c++) {
      slots.push({
        index: slots.length,
        row: r,
        col: c,
        ndcX: rowStartX + c * (cellW + gapX),
        ndcY,
        widthNdc: cellW,
        heightNdc: cellH,
      });
    }
  }

  return slots;
}

function computeCloudMeta(cloud: Glp1Data): NormalizedCloudMeta {
  const { width, height, focalPx, centerDepthM } = cloud.header;
  const centerDepth =
    Number.isFinite(centerDepthM) && centerDepthM > 0 ? centerDepthM : 3.0;
  const aspect =
    width > 0 && height > 0 && Number.isFinite(width / height)
      ? width / height
      : 4 / 3;
  const fovYDeg =
    height > 0 && focalPx > 0 ? computePhotoFovYDeg(height, focalPx) : 45;
  const halfH = centerDepth * Math.tan((fovYDeg * Math.PI) / 360);
  const halfW = halfH * aspect;
  const normScale = 1.0 / (2.0 * Math.max(halfW, halfH, 1e-4));
  return { aspect, halfW, halfH, centerDepth, normScale };
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

/**
 * Computes the shared screen-percentage and NDC frame rectangle enclosing the
 * active mini-cloud grid slots so the DOM border and WebGL backdrop align.
 */
export function computeContainerFrameRect(
  slots: readonly GridSlot[],
): ContainerFrameRect {
  let leftPct = 8;
  let topPct = 9;
  let widthPct = 84;
  let heightPct = 82;

  if (slots.length > 0) {
    let minLeft = 100;
    let maxRight = 0;
    let minTop = 100;
    let maxBottom = 0;

    for (const slot of slots) {
      const slotLeft = (slot.ndcX - slot.widthNdc * 0.5) * 50 + 50;
      const slotRight = (slot.ndcX + slot.widthNdc * 0.5) * 50 + 50;
      const slotTop = 50 - (slot.ndcY + slot.heightNdc * 0.5) * 50;
      const slotBottom = 50 - (slot.ndcY - slot.heightNdc * 0.5) * 50;
      minLeft = Math.min(minLeft, slotLeft);
      maxRight = Math.max(maxRight, slotRight);
      minTop = Math.min(minTop, slotTop);
      maxBottom = Math.max(maxBottom, slotBottom);
    }

    const left = Math.max(2, minLeft - 2.6);
    const right = Math.min(98, maxRight + 2.6);
    const top = Math.max(2.5, minTop - 7.5);
    const bottom = Math.min(97.5, maxBottom + 4.2);

    leftPct = left;
    topPct = top;
    widthPct = Math.max(20, right - left);
    heightPct = Math.max(20, bottom - top);
  }

  return {
    leftPct,
    topPct,
    widthPct,
    heightPct,
    ndcCenterX: (leftPct + widthPct * 0.5 - 50) / 50,
    ndcCenterY: (50 - (topPct + heightPct * 0.5)) / 50,
    widthNdc: widthPct / 50,
    heightNdc: heightPct / 50,
  };
}

export class ContainerLayer {
  private readonly points: THREE.Points<
    THREE.BufferGeometry,
    THREE.ShaderMaterial
  >;
  private readonly backdropMesh: THREE.Mesh<
    THREE.PlaneGeometry,
    THREE.ShaderMaterial
  >;
  private readonly cellCenters: THREE.Vector3[];
  private readonly cellScales: number[];
  private readonly photoMeta: NormalizedCloudMeta[] = [];
  private slots: GridSlot[] = [];
  private photoCount = 0;
  private isLayerVisible = false;
  private backdropOpacity = 0;

  private readonly tmpCamPos = new THREE.Vector3();
  private readonly tmpCamRight = new THREE.Vector3(1, 0, 0);
  private readonly tmpCamUp = new THREE.Vector3(0, 1, 0);
  private readonly tmpCamForward = new THREE.Vector3(0, 0, -1);

  constructor() {
    this.cellCenters = Array.from(
      { length: MAX_CONTAINER_PHOTOS },
      () => new THREE.Vector3(),
    );
    this.cellScales = new Array<number>(MAX_CONTAINER_PHOTOS).fill(1.0);

    const material = new THREE.ShaderMaterial({
      vertexShader: CONTAINER_VERTEX_SHADER,
      fragmentShader: CONTAINER_FRAGMENT_SHADER,
      transparent: true,
      depthTest: false,
      depthWrite: false,
      blending: THREE.NormalBlending,
      uniforms: {
        uCellCenter: { value: this.cellCenters },
        uCellScale: { value: this.cellScales },
        uCamRight: { value: this.tmpCamRight.clone() },
        uCamUp: { value: this.tmpCamUp.clone() },
        uCamForward: { value: this.tmpCamForward.clone() },
        uTimeSec: { value: 0 },
        uOpenProgress: { value: 1 },
        uMergeProgress: { value: 0 },
        uHoverIndex: { value: -1 },
        uHoverTilt: { value: new THREE.Vector2(0, 0) },
        uDimOthersIndex: { value: -1 },
        uDimOthersAmount: { value: 0 },
        uTargetPinWorld: { value: new THREE.Vector3(0, 0, 1) },
        uViewportHeight: { value: 1080 },
        uPhotoCount: { value: 1 },
      },
    });

    const emptyGeom = new THREE.BufferGeometry();
    this.points = new THREE.Points(emptyGeom, material);
    this.points.name = "ContainerLayerPoints";
    this.points.frustumCulled = false;
    this.points.renderOrder = 20;
    this.points.visible = false;

    const backdropMat = new THREE.ShaderMaterial({
      vertexShader: BACKDROP_VERTEX_SHADER,
      fragmentShader: BACKDROP_FRAGMENT_SHADER,
      transparent: true,
      depthTest: false,
      depthWrite: false,
      blending: THREE.NormalBlending,
      uniforms: {
        uColor: { value: new THREE.Color(GLOBE_THEME.containerBackdropHex) },
        uOpacity: { value: 0 },
        uPlaneSize: { value: new THREE.Vector2(1, 1) },
        uCornerRadius: { value: 0.032 },
      },
    });
    this.backdropMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(1, 1),
      backdropMat,
    );
    this.backdropMesh.name = "ContainerLayerBackdrop";
    this.backdropMesh.frustumCulled = false;
    this.backdropMesh.renderOrder = 15;
    this.backdropMesh.visible = false;
  }

  getObject(): THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial> {
    return this.points;
  }

  getBackdropObject(): THREE.Mesh<THREE.PlaneGeometry, THREE.ShaderMaterial> {
    return this.backdropMesh;
  }

  getPhotoCount(): number {
    return this.photoCount;
  }

  getSlots(): readonly GridSlot[] {
    return this.slots;
  }

  setVisible(visible: boolean): void {
    this.isLayerVisible = visible;
    this.points.visible = visible;
    this.backdropMesh.visible = visible && this.backdropOpacity > 0.004;
  }

  getSlotWorldCenter(
    index: number,
    target = new THREE.Vector3(),
  ): THREE.Vector3 {
    const clampedIdx = clamp(Math.floor(index), 0, MAX_CONTAINER_PHOTOS - 1);
    return target.copy(this.cellCenters[clampedIdx]);
  }

  getSlotWorldScale(index: number): number {
    const clampedIdx = clamp(Math.floor(index), 0, MAX_CONTAINER_PHOTOS - 1);
    return this.cellScales[clampedIdx];
  }

  loadPlaceClouds(clouds: Glp1Data[], targetPinWorld: THREE.Vector3): void {
    if (clouds.length < 1 || clouds.length > MAX_CONTAINER_PHOTOS) {
      throw new RangeError(
        `ContainerLayer expects 1..${MAX_CONTAINER_PHOTOS} clouds, got ${clouds.length}.`,
      );
    }

    let totalPoints = 0;
    for (const cloud of clouds) {
      totalPoints += cloud.header.pointCount;
    }

    const localPos = new Float32Array(totalPoints * 3);
    const colors = new Float32Array(totalPoints * 3);
    const edges = new Float32Array(totalPoints);
    const seeds = new Float32Array(totalPoints);
    const photoIndices = new Float32Array(totalPoints);
    const cellIndices = new Float32Array(totalPoints);

    this.photoMeta.length = 0;
    let cursor = 0;

    for (let pIdx = 0; pIdx < clouds.length; pIdx++) {
      const cloud = clouds[pIdx];
      const meta = computeCloudMeta(cloud);
      this.photoMeta.push(meta);

      const count = cloud.header.pointCount;
      const { centerDepth, normScale } = meta;

      for (let i = 0; i < count; i++) {
        const src3 = i * 3;
        const dst3 = (cursor + i) * 3;

        localPos[dst3] = cloud.positions[src3] * normScale;
        localPos[dst3 + 1] = cloud.positions[src3 + 1] * normScale;
        localPos[dst3 + 2] = clamp(
          (cloud.positions[src3 + 2] + centerDepth) * normScale,
          -0.85,
          0.85,
        );

        colors[dst3] = cloud.colors[src3];
        colors[dst3 + 1] = cloud.colors[src3 + 1];
        colors[dst3 + 2] = cloud.colors[src3 + 2];

        edges[cursor + i] = cloud.edgeWeights[i];
        seeds[cursor + i] = cloud.seeds[i];
        photoIndices[cursor + i] = pIdx;
        cellIndices[cursor + i] = pIdx;
      }

      cursor += count;
    }

    const geometry = new THREE.BufferGeometry();
    const posAttr = new THREE.BufferAttribute(localPos, 3);
    geometry.setAttribute("position", posAttr);
    geometry.setAttribute("aLocalPos", posAttr);
    geometry.setAttribute("aColor", new THREE.BufferAttribute(colors, 3));
    geometry.setAttribute("aEdge", new THREE.BufferAttribute(edges, 1));
    geometry.setAttribute("aSeed", new THREE.BufferAttribute(seeds, 1));
    geometry.setAttribute(
      "aPhotoIndex",
      new THREE.BufferAttribute(photoIndices, 1),
    );
    geometry.setAttribute(
      "aCellIndex",
      new THREE.BufferAttribute(cellIndices, 1),
    );

    const previous = this.points.geometry;
    this.points.geometry = geometry;
    previous.dispose();

    this.photoCount = clouds.length;
    const uniforms = this.points.material.uniforms;
    uniforms.uPhotoCount.value = clouds.length;
    (uniforms.uTargetPinWorld.value as THREE.Vector3).copy(targetPinWorld);
  }

  setGridLayout(slots: GridSlot[], camera: THREE.PerspectiveCamera): void {
    this.slots = slots.slice(0, MAX_CONTAINER_PHOTOS);

    camera.updateMatrixWorld(true);
    camera.getWorldPosition(this.tmpCamPos);
    this.tmpCamRight.setFromMatrixColumn(camera.matrixWorld, 0).normalize();
    this.tmpCamUp.setFromMatrixColumn(camera.matrixWorld, 1).normalize();
    this.tmpCamForward
      .setFromMatrixColumn(camera.matrixWorld, 2)
      .multiplyScalar(-1)
      .normalize();

    const uniforms = this.points.material.uniforms;
    (uniforms.uCamRight.value as THREE.Vector3).copy(this.tmpCamRight);
    (uniforms.uCamUp.value as THREE.Vector3).copy(this.tmpCamUp);
    (uniforms.uCamForward.value as THREE.Vector3).copy(this.tmpCamForward);

    const camDist = this.tmpCamPos.length();
    const cellDepth = clamp(camDist * 0.62, 0.75, 2.2);
    const halfFrustumH =
      Math.tan(THREE.MathUtils.degToRad(camera.fov) * 0.5) * cellDepth;
    const halfFrustumW = halfFrustumH * camera.aspect;

    const frameRect = computeContainerFrameRect(this.slots);
    const backdropDepth = cellDepth + 0.12;
    const bgHalfH =
      Math.tan(THREE.MathUtils.degToRad(camera.fov) * 0.5) * backdropDepth;
    const bgHalfW = bgHalfH * camera.aspect;
    const bgWidth = frameRect.widthNdc * bgHalfW;
    const bgHeight = frameRect.heightNdc * bgHalfH;

    this.backdropMesh.position
      .copy(this.tmpCamPos)
      .addScaledVector(this.tmpCamForward, backdropDepth)
      .addScaledVector(this.tmpCamRight, frameRect.ndcCenterX * bgHalfW)
      .addScaledVector(this.tmpCamUp, frameRect.ndcCenterY * bgHalfH);
    this.backdropMesh.quaternion.copy(camera.quaternion);
    this.backdropMesh.scale.set(bgWidth, bgHeight, 1);
    const bgUniforms = this.backdropMesh.material.uniforms;
    (bgUniforms.uPlaneSize.value as THREE.Vector2).set(bgWidth, bgHeight);
    bgUniforms.uCornerRadius.value = Math.min(bgWidth, bgHeight) * 0.032;

    for (let i = 0; i < this.slots.length; i++) {
      const slot = this.slots[i];
      const slotIdx = clamp(slot.index, 0, MAX_CONTAINER_PHOTOS - 1);

      const center = this.cellCenters[slotIdx];
      center
        .copy(this.tmpCamPos)
        .addScaledVector(this.tmpCamForward, cellDepth)
        .addScaledVector(this.tmpCamRight, slot.ndcX * halfFrustumW)
        .addScaledVector(this.tmpCamUp, slot.ndcY * halfFrustumH);

      const cellWWorld = slot.widthNdc * halfFrustumW;
      const cellHWorld = slot.heightNdc * halfFrustumH;
      const meta = this.photoMeta[slotIdx];
      const aspect = meta ? meta.aspect : 4 / 3;
      const normW = aspect >= 1.0 ? 1.0 : aspect;
      const normH = aspect >= 1.0 ? 1.0 / aspect : 1.0;
      const scale = 0.92 * Math.min(cellWWorld / normW, cellHWorld / normH);
      this.cellScales[slotIdx] = Math.max(scale, 0.01);
    }
  }

  setHoverIndex(
    index: number,
    pointerLocalX: number,
    pointerLocalY: number,
  ): void {
    const uniforms = this.points.material.uniforms;
    uniforms.uHoverIndex.value = index;
    (uniforms.uHoverTilt.value as THREE.Vector2).set(
      clamp(pointerLocalX, -1, 1),
      clamp(pointerLocalY, -1, 1),
    );
  }

  updateUniforms(params: ContainerUniformParams): void {
    const uniforms = this.points.material.uniforms;
    uniforms.uTimeSec.value = params.timeSec;
    uniforms.uOpenProgress.value = clamp(params.openProgress, 0, 1);
    uniforms.uMergeProgress.value = clamp(params.mergeProgress, 0, 1);
    uniforms.uDimOthersIndex.value = params.dimOthersIndex;
    uniforms.uDimOthersAmount.value = clamp(params.dimOthersAmount, 0, 1);
    (uniforms.uTargetPinWorld.value as THREE.Vector3).copy(
      params.targetPinWorld,
    );
    uniforms.uViewportHeight.value = Math.max(params.viewportHeight, 1);

    const openP = clamp(params.openProgress, 0, 1);
    const mergeP = clamp(params.mergeProgress, 0, 1);
    const rawBgOpacity =
      params.backdropOpacity !== undefined
        ? clamp(params.backdropOpacity, 0, 1)
        : openP * (1 - clamp(mergeP * 5.5, 0, 1));
    this.backdropOpacity = rawBgOpacity * GLOBE_THEME.containerBackdropAlpha;
    this.backdropMesh.material.uniforms.uOpacity.value = this.backdropOpacity;
    this.backdropMesh.visible =
      this.isLayerVisible && this.backdropOpacity > 0.004;
  }

  dispose(): void {
    this.points.geometry.dispose();
    this.points.material.dispose();
    this.backdropMesh.geometry.dispose();
    this.backdropMesh.material.dispose();
  }
}
