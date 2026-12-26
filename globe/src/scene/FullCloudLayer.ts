import * as THREE from "three";
import { computePhotoFovYDeg, type Glp1Data } from "../data/glp1";

const FULL_CLOUD_VERTEX_SHADER = /* glsl */ `
  precision highp float;

  attribute vec3 aColor;
  attribute float aEdge;
  attribute float aSeed;

  uniform float uTimeSec;
  uniform float uShiftEnabled;
  uniform float uViewportHeight;
  uniform float uCollapseProgress;
  uniform float uCenterDepth;
  uniform float uCellNormScale;
  uniform vec3 uTargetCellCenter;
  uniform float uTargetCellScale;
  uniform vec3 uCamRight;
  uniform vec3 uCamUp;
  uniform vec3 uCamForward;
  uniform float uOpacity;

  varying vec3 vColor;
  varying float vAlpha;
  varying float vEdge;

  mat2 rot2(float a) {
    float c = cos(a);
    float s = sin(a);
    return mat2(c, -s, s, c);
  }

  void main() {
    vec3 pivot = vec3(0.0, 0.0, -uCenterDepth);
    vec3 rel = position - pivot;

    // Gentle living shift around focal center when enabled (purely timeSec-driven).
    float c = clamp(uCollapseProgress, 0.0, 1.0);
    float shiftAmt = uShiftEnabled * (1.0 - c * 0.5);
    float yaw = sin(uTimeSec * 0.55) * radians(2.5) * shiftAmt;
    float pitch = cos(uTimeSec * 0.42 + 0.4) * radians(1.8) * shiftAmt;
    float breath = sin(uTimeSec * 0.95 + aSeed * 6.2831853) * 0.015 * aEdge * shiftAmt;

    vec3 shiftedRel = rel;
    shiftedRel.z += breath;
    shiftedRel.xz = rot2(yaw) * shiftedRel.xz;
    shiftedRel.yz = rot2(pitch) * shiftedRel.yz;

    vec3 fullWorldPos = pivot + shiftedRel;

    // Normalized local coordinates inside a container grid cell.
    vec3 cellLocal = shiftedRel * uCellNormScale;
    cellLocal.z = clamp(cellLocal.z, -0.85, 0.85);
    vec3 cellWorldPos = uTargetCellCenter
      + uCamRight * (cellLocal.x * uTargetCellScale)
      + uCamUp * (cellLocal.y * uTargetCellScale)
      - uCamForward * (cellLocal.z * uTargetCellScale);

    float ease = c * c * (3.0 - 2.0 * c);
    vec3 worldPos = mix(fullWorldPos, cellWorldPos, ease);

    vec4 mvPos = modelViewMatrix * vec4(worldPos, 1.0);
    gl_Position = projectionMatrix * mvPos;

    float vpScale = max(uViewportHeight / 1080.0, 0.35);
    float dist = max(-mvPos.z, 0.25);

    // Smoothly transition from crisp full-detail dots to mini-cloud sizing.
    float fullBase = mix(2.4, 3.6, aEdge) * (3.0 / dist);
    float miniBase = mix(2.8, 4.0, aEdge) * (1.8 / dist);
    float pointPx = mix(fullBase, miniBase, ease) * vpScale;
    gl_PointSize = clamp(pointPx, 1.2 * vpScale, 10.0 * vpScale);

    vColor = aColor;
    vAlpha = clamp(uOpacity, 0.0, 1.0);
    vEdge = aEdge;
  }
`;

const FULL_CLOUD_FRAGMENT_SHADER = /* glsl */ `
  precision highp float;

  varying vec3 vColor;
  varying float vAlpha;
  varying float vEdge;

  void main() {
    vec2 centered = gl_PointCoord - vec2(0.5);
    float dist = length(centered);
    if (dist > 0.5) {
      discard;
    }

    float disc = 1.0 - smoothstep(0.14, 0.5, dist);
    float core = 1.0 - smoothstep(0.0, 0.3, dist);
    vec3 color = vColor + vec3(0.05, 0.04, 0.025) * core * vEdge;
    float alpha = disc * vAlpha;
    if (alpha <= 0.004) {
      discard;
    }

    gl_FragColor = vec4(color, alpha);
  }
`;

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

export class FullCloudLayer {
  private readonly group: THREE.Group;
  private readonly points: THREE.Points<
    THREE.BufferGeometry,
    THREE.ShaderMaterial
  >;
  private fovYDeg: number | null = null;
  private centerDepth = 3.0;
  private photoAspect: number | null = null;
  private miniOpacity = 0;
  private fullOpacity = 1;

  constructor() {
    this.group = new THREE.Group();
    this.group.name = "FullCloudLayer";

    const material = new THREE.ShaderMaterial({
      vertexShader: FULL_CLOUD_VERTEX_SHADER,
      fragmentShader: FULL_CLOUD_FRAGMENT_SHADER,
      transparent: true,
      depthTest: true,
      depthWrite: true,
      blending: THREE.NormalBlending,
      uniforms: {
        uTimeSec: { value: 0 },
        uShiftEnabled: { value: 1 },
        uViewportHeight: { value: 1080 },
        uCollapseProgress: { value: 0 },
        uCenterDepth: { value: 3.0 },
        uCellNormScale: { value: 0.25 },
        uTargetCellCenter: { value: new THREE.Vector3(0, 0, -3) },
        uTargetCellScale: { value: 1.0 },
        uCamRight: { value: new THREE.Vector3(1, 0, 0) },
        uCamUp: { value: new THREE.Vector3(0, 1, 0) },
        uCamForward: { value: new THREE.Vector3(0, 0, -1) },
        uOpacity: { value: 1.0 },
      },
    });

    this.points = new THREE.Points(new THREE.BufferGeometry(), material);
    this.points.name = "FullCloudPoints";
    this.points.frustumCulled = false;
    this.points.renderOrder = 30;
    this.group.add(this.points);
    this.group.visible = false;
  }

  getObject(): THREE.Group {
    return this.group;
  }

  getFovYDeg(): number | null {
    return this.fovYDeg;
  }

  getCenterDepth(): number {
    return this.centerDepth;
  }

  getPhotoAspect(): number | null {
    return this.photoAspect;
  }

  getCrossfade(): { miniOpacity: number; fullOpacity: number } {
    return { miniOpacity: this.miniOpacity, fullOpacity: this.fullOpacity };
  }

  setCloud(cloud: Glp1Data): void {
    const { width, height, focalPx, centerDepthM } = cloud.header;
    this.centerDepth =
      Number.isFinite(centerDepthM) && centerDepthM > 0 ? centerDepthM : 3.0;
    this.photoAspect =
      width > 0 && height > 0 && Number.isFinite(width / height)
        ? width / height
        : 4 / 3;
    this.fovYDeg =
      height > 0 && focalPx > 0 ? computePhotoFovYDeg(height, focalPx) : 45;

    const halfH = this.centerDepth * Math.tan((this.fovYDeg * Math.PI) / 360);
    const halfW = halfH * this.photoAspect;
    const cellNormScale = 1.0 / (2.0 * Math.max(halfW, halfH, 1e-4));

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute(
      "position",
      new THREE.BufferAttribute(cloud.positions, 3),
    );
    geometry.setAttribute("aColor", new THREE.BufferAttribute(cloud.colors, 3));
    geometry.setAttribute(
      "aEdge",
      new THREE.BufferAttribute(cloud.edgeWeights, 1),
    );
    geometry.setAttribute("aSeed", new THREE.BufferAttribute(cloud.seeds, 1));

    const previous = this.points.geometry;
    this.points.geometry = geometry;
    previous.dispose();

    const uniforms = this.points.material.uniforms;
    uniforms.uCenterDepth.value = this.centerDepth;
    uniforms.uCellNormScale.value = cellNormScale;
  }

  setCrossfade(miniOpacity: number, fullOpacity: number): void {
    this.miniOpacity = clamp01(miniOpacity);
    this.fullOpacity = clamp01(fullOpacity);
    this.points.material.uniforms.uOpacity.value = this.fullOpacity;
  }

  setCameraBasis(camera: THREE.PerspectiveCamera): void {
    camera.updateMatrixWorld(true);
    const uniforms = this.points.material.uniforms;
    (uniforms.uCamRight.value as THREE.Vector3)
      .setFromMatrixColumn(camera.matrixWorld, 0)
      .normalize();
    (uniforms.uCamUp.value as THREE.Vector3)
      .setFromMatrixColumn(camera.matrixWorld, 1)
      .normalize();
    (uniforms.uCamForward.value as THREE.Vector3)
      .setFromMatrixColumn(camera.matrixWorld, 2)
      .multiplyScalar(-1)
      .normalize();
  }

  update(
    timeSec: number,
    shiftEnabled: boolean | number,
    viewportHeight: number,
    collapseProgress: number,
    targetCellCenter: THREE.Vector3,
    targetCellScale: number,
  ): void {
    const uniforms = this.points.material.uniforms;
    const clampedCollapse = clamp01(collapseProgress);
    const shiftValue =
      typeof shiftEnabled === "number"
        ? clamp01(shiftEnabled)
        : shiftEnabled
          ? 1.0
          : 0.0;

    uniforms.uTimeSec.value = timeSec;
    uniforms.uShiftEnabled.value = shiftValue;
    uniforms.uViewportHeight.value = Math.max(viewportHeight, 1);
    uniforms.uCollapseProgress.value = clampedCollapse;
    (uniforms.uTargetCellCenter.value as THREE.Vector3).copy(targetCellCenter);
    uniforms.uTargetCellScale.value = Math.max(targetCellScale, 0.01);

    // Disable depth testing/writes mid-collapse so transitioning points blend cleanly over the container.
    const fullyOpen = clampedCollapse <= 0.01;
    this.points.material.depthTest = fullyOpen;
    this.points.material.depthWrite = fullyOpen;
  }

  setVisible(visible: boolean): void {
    this.group.visible = visible;
  }

  dispose(): void {
    this.points.geometry.dispose();
    this.points.material.dispose();
  }
}
