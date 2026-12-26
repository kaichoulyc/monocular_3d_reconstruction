import * as THREE from "three";
import type { EarthDotsData } from "../data/earthDots";
import type { ArcEntry, PlaceEntry } from "../types/manifest";
import type { SceneEvalState } from "../types/state";
import { GLOBE_RADIUS, globeEulerForLatLon, latLonToVec3 } from "./geo";
import { GLOBE_THEME } from "./theme";

const MAX_RIPPLES = 4;
const ARC_SEGMENTS = 48;

const DOT_VERTEX_SHADER = /* glsl */ `
  attribute float aSeed;

  uniform float uTime;
  uniform float uPixelRatio;
  uniform vec3 uRippleOrigin[4];
  uniform float uRippleStart[4];
  uniform float uRippleStrength[4];

  varying float vFacing;
  varying float vRipple;

  void main() {
    vec3 unitPos = normalize(position);
    vec4 worldPos = modelMatrix * vec4(position, 1.0);
    vec3 worldNormal = normalize(mat3(modelMatrix) * unitPos);
    vec3 viewDir = normalize(cameraPosition - worldPos.xyz);
    vFacing = dot(worldNormal, viewDir);

    float rippleSum = 0.0;
    for (int i = 0; i < 4; i++) {
      float strength = uRippleStrength[i];
      if (strength <= 0.0) {
        continue;
      }
      float age = uTime - uRippleStart[i];
      if (age < 0.0 || age > 3.8) {
        continue;
      }
      float angle = acos(clamp(dot(unitPos, uRippleOrigin[i]), -1.0, 1.0));
      float waveRadius = age * 0.72;
      float band = (angle - waveRadius) / 0.085;
      float ring = exp(-band * band);
      float env = smoothstep(0.0, 0.08, age) * exp(-age * 1.15);
      rippleSum += ring * env * strength;
    }
    vRipple = clamp(rippleSum, 0.0, 1.5);

    vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
    float jitter = 0.72 + 0.65 * aSeed;
    float frontScale = mix(0.68, 1.0, smoothstep(-0.15, 0.35, vFacing));
    float rippleBoost = 1.0 + 1.1 * min(vRipple, 1.0);
    float baseSize = 3.8 * jitter * frontScale * rippleBoost;
    gl_PointSize = min(
      baseSize * (3.15 / max(0.6, -mvPosition.z)) * uPixelRatio,
      24.0 * uPixelRatio
    );
    gl_Position = projectionMatrix * mvPosition;
  }
`;

const DOT_FRAGMENT_SHADER = /* glsl */ `
  uniform float uDimFactor;
  uniform vec3 uFrontColor;
  uniform vec3 uBackColor;
  uniform vec3 uAccentColor;

  varying float vFacing;
  varying float vRipple;

  void main() {
    vec2 uv = gl_PointCoord - vec2(0.5);
    float r = length(uv);
    if (r > 0.5) {
      discard;
    }

    float disc = 1.0 - smoothstep(0.14, 0.5, r);
    float frontMask = smoothstep(-0.18, 0.38, vFacing);
    vec3 baseColor = mix(uBackColor, uFrontColor, frontMask);
    vec3 color = mix(baseColor, uAccentColor, clamp(vRipple * 0.95, 0.0, 1.0));

    float baseAlpha = mix(0.22, 0.94, frontMask);
    float rippleAlpha = min(vRipple * 0.65, 0.65);
    float dimScale = 1.0 - 0.68 * clamp(uDimFactor, 0.0, 1.0);
    float alpha = disc * clamp(baseAlpha + rippleAlpha, 0.0, 1.0) * dimScale;

    gl_FragColor = vec4(color, alpha);
  }
`;

const SHELL_VERTEX_SHADER = /* glsl */ `
  varying vec3 vWorldNormal;
  varying vec3 vViewDir;

  void main() {
    vec4 worldPos = modelMatrix * vec4(position, 1.0);
    vWorldNormal = normalize(mat3(modelMatrix) * normal);
    vViewDir = normalize(cameraPosition - worldPos.xyz);
    gl_Position = projectionMatrix * viewMatrix * worldPos;
  }
`;

const SHELL_FRAGMENT_SHADER = /* glsl */ `
  uniform float uDimFactor;
  uniform vec3 uRimColor;
  uniform vec3 uBodyColor;

  varying vec3 vWorldNormal;
  varying vec3 vViewDir;

  void main() {
    float ndotv = clamp(dot(normalize(vWorldNormal), normalize(vViewDir)), 0.0, 1.0);
    float fresnel = pow(max(1.0 - ndotv, 1e-4), 3.2);
    vec3 color = mix(uBodyColor, uRimColor, fresnel * 0.85);
    float dimScale = 1.0 - 0.65 * clamp(uDimFactor, 0.0, 1.0);
    float alpha = (0.14 + 0.28 * fresnel) * dimScale;
    gl_FragColor = vec4(color, alpha);
  }
`;

function hashSeed(index: number, x: number, y: number, z: number): number {
  const s =
    Math.sin(index * 12.9898 + x * 78.233 + y * 37.719 + z * 93.173) *
    43758.5453123;
  return s - Math.floor(s);
}

function buildDotGeometry(dots: EarthDotsData): THREE.BufferGeometry {
  const geometry = new THREE.BufferGeometry();
  const positions = new Float32Array(dots.positions);
  const seeds = new Float32Array(dots.count);

  for (let i = 0; i < dots.count; i++) {
    const i3 = i * 3;
    seeds[i] = hashSeed(
      i,
      positions[i3],
      positions[i3 + 1],
      positions[i3 + 2],
    );
  }

  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("aSeed", new THREE.BufferAttribute(seeds, 1));
  return geometry;
}

/**
 * Renders the translucent dot-matrix Earth, subtle Fresnel ocean shell,
 * 4-slot warm-amber radial pulse ripples, and elevated dashed 3D Bezier arcs.
 */
export class EarthLayer {
  readonly group = new THREE.Group();

  private readonly dotsPoints: THREE.Points;
  private readonly dotsGeometry: THREE.BufferGeometry;
  private readonly dotsMaterial: THREE.ShaderMaterial;

  private readonly shellMesh: THREE.Mesh;
  private readonly shellGeometry: THREE.SphereGeometry;
  private readonly shellMaterial: THREE.ShaderMaterial;

  private readonly arcsGroup = new THREE.Group();
  private readonly arcMaterial: THREE.LineDashedMaterial;

  private readonly rippleOrigins: THREE.Vector3[];
  private readonly rippleStarts: number[];
  private readonly rippleStrengths: number[];
  private nextRippleSlot = 0;

  private frozen = false;
  private dimFactor = 0;
  private lastTimeSec = 0;

  constructor(dots: EarthDotsData, pixelRatio = 1) {
    this.rippleOrigins = Array.from(
      { length: MAX_RIPPLES },
      () => new THREE.Vector3(0, 1, 0),
    );
    this.rippleStarts = Array.from({ length: MAX_RIPPLES }, () => -100);
    this.rippleStrengths = Array.from({ length: MAX_RIPPLES }, () => 0);

    this.dotsGeometry = buildDotGeometry(dots);
    this.dotsMaterial = new THREE.ShaderMaterial({
      uniforms: {
        uTime: { value: 0 },
        uPixelRatio: { value: Math.max(1, Math.min(2, pixelRatio)) },
        uDimFactor: { value: 0 },
        uRippleOrigin: { value: this.rippleOrigins },
        uRippleStart: { value: this.rippleStarts },
        uRippleStrength: { value: this.rippleStrengths },
        uFrontColor: { value: new THREE.Color(GLOBE_THEME.earthFrontHex) },
        uBackColor: { value: new THREE.Color(GLOBE_THEME.earthBackHex) },
        uAccentColor: { value: new THREE.Color(GLOBE_THEME.earthAccentHex) },
      },
      vertexShader: DOT_VERTEX_SHADER,
      fragmentShader: DOT_FRAGMENT_SHADER,
      transparent: true,
      depthWrite: false,
      blending: THREE.NormalBlending,
    });
    this.dotsPoints = new THREE.Points(this.dotsGeometry, this.dotsMaterial);

    this.shellGeometry = new THREE.SphereGeometry(GLOBE_RADIUS * 0.996, 48, 32);
    this.shellMaterial = new THREE.ShaderMaterial({
      uniforms: {
        uDimFactor: { value: 0 },
        uRimColor: { value: new THREE.Color(GLOBE_THEME.shellRimHex) },
        uBodyColor: { value: new THREE.Color(GLOBE_THEME.shellBodyHex) },
      },
      vertexShader: SHELL_VERTEX_SHADER,
      fragmentShader: SHELL_FRAGMENT_SHADER,
      transparent: true,
      depthWrite: false,
    });
    this.shellMesh = new THREE.Mesh(this.shellGeometry, this.shellMaterial);

    this.arcMaterial = new THREE.LineDashedMaterial({
      color: new THREE.Color(GLOBE_THEME.arcHex),
      transparent: true,
      opacity: 0.42,
      dashSize: 0.032,
      gapSize: 0.024,
      depthWrite: false,
    });

    this.group.add(this.shellMesh);
    this.group.add(this.dotsPoints);
    this.group.add(this.arcsGroup);
  }

  setPixelRatio(pixelRatio: number): void {
    this.dotsMaterial.uniforms.uPixelRatio.value = Math.max(
      1,
      Math.min(2, pixelRatio),
    );
  }

  setFrozen(frozen: boolean): void {
    this.frozen = frozen;
  }

  isFrozen(): boolean {
    return this.frozen;
  }

  setDimFactor(dimFactor: number): void {
    const clamped = THREE.MathUtils.clamp(dimFactor, 0, 1);
    this.dimFactor = clamped;
    this.dotsMaterial.uniforms.uDimFactor.value = clamped;
    this.shellMaterial.uniforms.uDimFactor.value = clamped;
    this.arcMaterial.opacity = 0.42 * (1 - 0.72 * clamped);
  }

  setVisible(visible: boolean): void {
    this.group.visible = visible;
  }

  setArcsVisible(visible: boolean): void {
    this.arcsGroup.visible = visible;
  }

  setRotation(latDeg: number, lonDeg: number): void {
    this.group.rotation.copy(globeEulerForLatLon(latDeg, lonDeg));
    this.group.updateMatrixWorld(true);
  }

  triggerRipple(
    unitPos: THREE.Vector3,
    timeSec: number,
    strength = 1.0,
  ): void {
    const slot = this.nextRippleSlot;
    this.nextRippleSlot = (this.nextRippleSlot + 1) % MAX_RIPPLES;
    this.rippleOrigins[slot].copy(unitPos).normalize();
    this.rippleStarts[slot] = timeSec;
    this.rippleStrengths[slot] = Math.max(0, strength);
  }

  setArcs(places: PlaceEntry[], arcs: ArcEntry[]): void {
    this.clearArcs();
    const byId = new Map<string, PlaceEntry>();
    for (const place of places) {
      byId.set(place.id, place);
    }

    for (const arc of arcs) {
      const from = byId.get(arc.from);
      const to = byId.get(arc.to);
      if (!from || !to || from.id === to.id) {
        continue;
      }

      const start = latLonToVec3(from.lat, from.lon, GLOBE_RADIUS);
      const end = latLonToVec3(to.lat, to.lon, GLOBE_RADIUS);
      const chordLen = start.distanceTo(end);
      const mid = start.clone().add(end).multiplyScalar(0.5);
      if (mid.lengthSq() < 1e-6) {
        mid.set(0, 1, 0);
      } else {
        mid.normalize();
      }
      const peakRadius = GLOBE_RADIUS + 0.12 + 0.34 * (chordLen * 0.5);
      mid.multiplyScalar(peakRadius);

      const curve = new THREE.QuadraticBezierCurve3(start, mid, end);
      const points = curve.getPoints(ARC_SEGMENTS);
      const geometry = new THREE.BufferGeometry().setFromPoints(points);
      const line = new THREE.Line(geometry, this.arcMaterial);
      line.computeLineDistances();
      this.arcsGroup.add(line);
    }
  }

  update(timeSec: number): void {
    if (this.frozen) {
      return;
    }
    this.lastTimeSec = timeSec;
    this.dotsMaterial.uniforms.uTime.value = timeSec;
  }

  applyEvalState(state: SceneEvalState): void {
    this.setVisible(state.earthVisible);
    this.setFrozen(state.earthFrozen);
    this.setDimFactor(state.earthDimFactor);
    this.setArcsVisible(state.showArcs);
    this.setRotation(state.globeRotLatDeg, state.globeRotLonDeg);
    if (!state.earthFrozen) {
      this.lastTimeSec = state.timeSec;
    }
    this.dotsMaterial.uniforms.uTime.value = this.lastTimeSec;
  }

  getGlobeMatrix(): THREE.Matrix4 {
    this.group.updateMatrixWorld(true);
    return this.group.matrixWorld;
  }

  getDimFactor(): number {
    return this.dimFactor;
  }

  dispose(): void {
    this.clearArcs();
    this.arcMaterial.dispose();
    this.dotsGeometry.dispose();
    this.dotsMaterial.dispose();
    this.shellGeometry.dispose();
    this.shellMaterial.dispose();
  }

  private clearArcs(): void {
    for (const child of [...this.arcsGroup.children]) {
      if (child instanceof THREE.Line) {
        child.geometry.dispose();
      }
      this.arcsGroup.remove(child);
    }
  }
}
