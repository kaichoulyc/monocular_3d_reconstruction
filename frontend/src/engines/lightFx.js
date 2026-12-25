import * as THREE from "three";
import { MAX_DYNO_LIGHTS } from "./splatEffectsDyno.js";

const MAX_POINT_LIGHTS = 4;
const TWO_PI = Math.PI * 2;
const DOWN_VEC = new THREE.Vector3(0, -1, 0);
const ANTIPARALLEL_AXIS = new THREE.Vector3(1, 0, 0);

function wrapRadians(angle) {
  return ((angle % TWO_PI) + TWO_PI) % TWO_PI;
}

/**
 * Return a strictly 2*PI-periodic phase angle for a light emitter so looping
 * MP4 exports satisfy f(0) === f(T) for any integer harmonic of this phase.
 */
export function evalLightPhase(light, timeSec, loopDurationSec = 4.0) {
  const dur = Math.max(0.5, Number(loopDurationSec) || 4.0);
  const cycles = Math.max(1, Math.round(Number(light?.speed) || 1));
  const p = Number(light?.phase) || 0;
  return (2 * Math.PI * cycles * timeSec) / dur + p;
}

/**
 * Return phase angle for volumetric light rays and headlight starburst streaks,
 * scaled by per-light `ray_speed` and global `globalRaySpeed` multipliers.
 * Setting either multiplier to 0 freezes ray motion at `light.phase`.
 */
export function evalRayPhase(
  light,
  timeSec,
  loopDurationSec = 4.0,
  globalRaySpeed = 1.0,
) {
  const dur = Math.max(0.5, Number(loopDurationSec) || 4.0);
  const baseCycles = Math.max(1, Math.round(Number(light?.speed) || 1));
  const localRay =
    light?.ray_speed != null && Number.isFinite(Number(light.ray_speed))
      ? Math.max(0, Number(light.ray_speed))
      : 1.0;
  const globalMul =
    globalRaySpeed != null && Number.isFinite(Number(globalRaySpeed))
      ? Math.max(0, Number(globalRaySpeed))
      : 1.0;
  const p = Number(light?.phase) || 0;
  return (2 * Math.PI * baseCycles * localRay * globalMul * timeSec) / dur + p;
}

/**
 * Evaluate deterministic, exactly periodic animation boost for a light emitter.
 * Guarantees `evalLightFactor(l, 0, T) === evalLightFactor(l, T, T)`.
 */
export function evalLightFactor(light, timeSec, loopDurationSec = 4.0) {
  if (!light || light.enabled === false) return 0;
  const phase = evalLightPhase(light, timeSec, loopDurationSec);
  const p = Number(light.phase) || 0;
  const amp = Math.max(0, Number(light.amplitude) || 0);
  const base = Math.max(0, Number(light.intensity) || 1);

  switch (light.preset) {
    case "lantern_flicker": {
      const wave =
        0.5 * Math.sin(phase) +
        0.3 * Math.sin(2 * phase + 0.7 * p) +
        0.2 * Math.sin(3 * phase + 1.9 * p);
      return Math.max(0, base * (1 + amp * wave));
    }
    case "headlight_flare": {
      const shimmer =
        0.65 * Math.sin(phase) +
        0.25 * Math.cos(2 * phase - p) +
        0.1 * Math.sin(3 * phase + 0.5 * p);
      return Math.max(0, base * (1 + amp * shimmer));
    }
    case "taillight_glow": {
      const pulse = 0.75 * Math.sin(phase) + 0.25 * Math.sin(2 * phase);
      return Math.max(0, base * (1 + amp * pulse));
    }
    case "streetlight_shimmer": {
      const twinkle = 0.65 * Math.sin(phase) + 0.35 * Math.sin(3 * phase);
      return Math.max(0, base * (1 + amp * twinkle));
    }
    case "traffic_blink": {
      const s = 0.5 + 0.5 * Math.sin(phase);
      const pulse = s * s * (3 - 2 * s);
      return Math.max(0, base * (1 - amp + amp * 1.45 * pulse));
    }
    case "steady":
    default:
      return base;
  }
}

/**
 * Compute the unit beam direction in glTF Y-up space for a volumetric light.
 * - Headlights aim forward toward camera (+Z), tilted slightly down (-10 deg).
 * - Streetlights and other coned lights aim straight down (-Y) by default.
 */
export function computeBeamDirectionGltf(light) {
  const isHeadlight =
    light?.kind === "headlight" || light?.preset === "headlight_flare";
  const yawInput = Number(light?.cone_yaw_deg) || 0;
  const pitchInput = Number(light?.cone_pitch_deg) || 0;

  let dx;
  let dy;
  let dz;
  if (isHeadlight) {
    const yawRad = (yawInput * Math.PI) / 180;
    const pitchDeg = Math.max(-70, Math.min(70, -10 + pitchInput));
    const pitchRad = (pitchDeg * Math.PI) / 180;
    const cp = Math.cos(pitchRad);
    dx = Math.sin(yawRad) * cp;
    dy = Math.sin(pitchRad);
    dz = Math.cos(yawRad) * cp;
  } else {
    const yawRad = (Math.max(-75, Math.min(75, yawInput)) * Math.PI) / 180;
    const pitchRad = (Math.max(-75, Math.min(75, pitchInput)) * Math.PI) / 180;
    dx = Math.sin(yawRad) * Math.cos(pitchRad);
    dy = -Math.cos(pitchRad) * Math.cos(yawRad);
    dz = Math.sin(pitchRad);
  }
  const len = Math.hypot(dx, dy, dz) || 1;
  return [dx / len, dy / len, dz / len];
}

export function cvToGltfPosition(posCv) {
  const x = Number(posCv?.[0]) || 0;
  const y = Number(posCv?.[1]) || 0;
  const z = Number(posCv?.[2]) || 0;
  return [x, -y, -z];
}

export function gltfToCvPosition(posGltf) {
  const x = Number(posGltf?.[0]) || 0;
  const y = Number(posGltf?.[1]) || 0;
  const z = Number(posGltf?.[2]) || 0;
  return [x, -y, -z];
}

function kindToMode(light) {
  if (light?.kind === "headlight" || light?.preset === "headlight_flare") {
    return 1;
  }
  if (light?.kind === "lantern" || light?.preset === "lantern_flicker") {
    return 2;
  }
  if (light?.kind === "taillight" || light?.preset === "taillight_glow") {
    return 3;
  }
  return 0;
}

/**
 * Create two orthogonal tapered trapezoid blades in XY and ZY planes.
 * Apex sits at y = 0 (narrow lens origin) and widens to y = -1 (far tip).
 */
function createTaperedBladeGeometry() {
  const yTop = 0.0;
  const yBot = -1.0;
  const wTop = 0.07;
  const wBot = 1.0;
  const positions = new Float32Array([
    // Plane 1 (XY)
    -wTop, yTop, 0,
     wTop, yTop, 0,
     wBot, yBot, 0,
    -wTop, yTop, 0,
     wBot, yBot, 0,
    -wBot, yBot, 0,
    // Plane 2 (ZY)
    0, yTop, -wTop,
    0, yTop,  wTop,
    0, yBot,  wBot,
    0, yTop, -wTop,
    0, yBot,  wBot,
    0, yBot, -wBot,
  ]);
  const uvs = new Float32Array([
    // Plane 1
    0, 1, 1, 1, 1, 0,
    0, 1, 1, 0, 0, 0,
    // Plane 2
    0, 1, 1, 1, 1, 0,
    0, 1, 1, 0, 0, 0,
  ]);
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geom.setAttribute("uv", new THREE.BufferAttribute(uvs, 2));
  geom.computeVertexNormals();
  return geom;
}

const BILLBOARD_VERT = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const HALO_FRAG = /* glsl */ `
uniform vec3 uColor;
uniform float uFactor;
uniform float uPhase;
uniform float uOpacity;
uniform int uKindMode;
varying vec2 vUv;

void main() {
  vec2 p = (vUv - 0.5) * 2.0;
  float r = length(p);
  if (r >= 1.0) discard;
  float edgeMask = smoothstep(1.0, 0.72, r);
  float ang = atan(p.y, p.x);

  vec3 col = uColor;
  float intensity = 0.0;

  if (uKindMode == 1) {
    // Headlight: hot white core + animated 6-point starburst + anamorphic streak
    float core = exp(-r * 7.5) * 1.45;
    float halo = exp(-r * 2.35) * 0.72;
    float breath = 0.85 + 0.30 * sin(uPhase);
    float rayAngle = ang * 3.0 + sin(uPhase) * 0.14;
    float ray6 = pow(max(0.0, abs(cos(rayAngle))), 16.0);
    float rayFine = pow(max(0.0, abs(cos(ang * 6.0 - sin(uPhase) * 0.18))), 26.0);
    float rayLen = exp(-r * (2.6 - 0.55 * sin(uPhase))) * (1.0 - smoothstep(0.0, 0.08, r) * 0.2);
    float sparkle = 0.65 + 0.35 * sin(uPhase * 2.0 + ang * 3.0);
    float star = (ray6 * 0.95 + rayFine * 0.45) * rayLen * breath * sparkle;
    float streak = exp(-abs(p.y) * 19.0) * exp(-abs(p.x) * 2.0) * (0.95 + 0.25 * sin(uPhase));
    float ring = exp(-pow((r - 0.38) * 10.0, 2.0)) * 0.16 * (0.75 + 0.25 * cos(uPhase));
    intensity = core + halo + star + streak + ring;
    col = mix(uColor, vec3(1.0, 0.99, 0.96), clamp(core * 0.75 + star * 0.55, 0.0, 0.9));
  } else if (uKindMode == 2) {
    // Lantern: saturated warm ember core + wide paper-lantern aura + organic flame flicker
    float core = exp(-r * 4.2) * 1.35;
    float aura = exp(-r * 1.85) * 0.92;
    float flame = 0.9 + 0.14 * sin(ang * 2.0 + uPhase) * smoothstep(0.05, 0.6, r);
    float peakWarm = smoothstep(0.85, 1.55, uFactor);
    vec3 emberCol = mix(uColor, vec3(1.0, 0.68, 0.28), 0.28 + 0.38 * peakWarm);
    col = mix(emberCol, vec3(1.0, 0.92, 0.68), clamp(core * 0.45, 0.0, 0.65));
    intensity = (core + aura) * flame;
  } else if (uKindMode == 3) {
    // Taillight: vivid crimson core + wide red bloom + horizontal streak
    float core = exp(-r * 5.8) * 1.35;
    float aura = exp(-r * 2.2) * 0.80;
    float streak = exp(-abs(p.y) * 12.0) * exp(-abs(p.x) * 2.6) * 0.85;
    intensity = core + aura + streak;
    col = mix(uColor, vec3(1.0, 0.42, 0.30), clamp(core * 0.38, 0.0, 0.55));
  } else {
    // Streetlight / Traffic: bright lamp core + soft 4-point twinkle + wide scatter
    float core = exp(-r * 5.5) * 1.30;
    float aura = exp(-r * 2.1) * 0.78;
    float twinkle =
      pow(max(0.0, abs(cos(ang * 2.0))), 18.0) *
      exp(-r * 3.0) *
      (0.55 + 0.35 * sin(uPhase * 2.0));
    intensity = core + aura + twinkle;
    col = mix(uColor, vec3(1.0), clamp(core * 0.42, 0.0, 0.55));
  }

  float energy = intensity * edgeMask * uOpacity;
  gl_FragColor = vec4(col * energy, clamp(energy, 0.0, 1.0));
}
`;

const BEAM_VERT = /* glsl */ `
varying vec2 vUv;
varying vec3 vNormalView;
varying vec3 vViewPos;
void main() {
  vUv = uv;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  vViewPos = -mv.xyz;
  vNormalView = normalize(normalMatrix * normal);
  gl_Position = projectionMatrix * mv;
}
`;

const BEAM_CONE_FRAG = /* glsl */ `
uniform vec3 uColor;
uniform float uOpacity;
uniform float uPhase;
uniform float uCore;
varying vec2 vUv;
varying vec3 vNormalView;
varying vec3 vViewPos;

void main() {
  // ConeGeometry uv.y = 1.0 at apex (lens), 0.0 at far base
  float along = clamp(1.0 - vUv.y, 0.0, 1.0);
  float apexRamp = smoothstep(0.0, 0.06, along);
  float lenFade = pow(1.0 - along, uCore > 0.5 ? 1.35 : 1.55);

  // Strictly 2*PI-periodic angular ray shafts fanning from the lens
  float ang = vUv.x * 6.2831853;
  float s1 = 0.5 + 0.5 * sin(ang * 5.0 + uPhase);
  float s2 = 0.5 + 0.5 * sin(ang * 9.0 - uPhase + along * 2.4);
  float s3 = 0.5 + 0.5 * cos(ang * 13.0 + 2.0 * uPhase);
  float shafts = pow(0.45 * s1 + 0.35 * s2 + 0.20 * s3, 1.65);
  float shaftMask = mix(0.38, 1.0, shafts);

  // Outward-streaming light/mist waves along the beam (2*PI-periodic in uPhase)
  float flow = 0.72 + 0.28 * sin(along * 12.56637 - uPhase * 2.0);
  float dust = 0.85 + 0.15 * cos(along * 25.13274 - uPhase * 3.0 + ang * 4.0);

  // Lifted Fresnel keeps oncoming headlights visible even head-on
  vec3 v = normalize(vViewPos);
  float ndotv = abs(dot(normalize(vNormalView), v));
  float edge = mix(0.32, 1.0, pow(ndotv, 1.15));

  float alpha = apexRamp * lenFade * shaftMask * flow * dust * edge * uOpacity;
  vec3 col = mix(uColor, vec3(1.0, 0.99, 0.95), uCore * 0.45 * (1.0 - along * 0.6));
  gl_FragColor = vec4(col * alpha, clamp(alpha, 0.0, 1.0));
}
`;

const BEAM_BLADE_FRAG = /* glsl */ `
uniform vec3 uColor;
uniform float uOpacity;
uniform float uPhase;
varying vec2 vUv;

void main() {
  float along = clamp(1.0 - vUv.y, 0.0, 1.0);
  float across = (vUv.x - 0.5) * 2.0; // -1..1 across the blade width
  float sideFade = pow(max(0.0, 1.0 - abs(across)), 1.35);
  float apexRamp = smoothstep(0.0, 0.05, along);
  float lenFade = pow(1.0 - along, 1.28);

  // Fanning internal crepuscular ray streaks radiating from apex
  float r1 = pow(max(0.0, 0.5 + 0.5 * sin(across * 10.5 + uPhase * 1.0)), 3.0);
  float r2 = pow(max(0.0, 0.5 + 0.5 * cos(across * 16.5 - uPhase * 1.0 + along * 1.8)), 3.2);
  float r3 = exp(-abs(across) * 3.6); // strong central light shaft
  float rays = clamp(r3 * 0.72 + r1 * 0.55 + r2 * 0.42, 0.0, 1.35);

  // Animated outward-streaming pulse waves along the beam
  float stream = 0.62 + 0.38 * sin(along * 12.56637 - uPhase * 2.0 + across * 2.2);
  float alpha = sideFade * apexRamp * lenFade * rays * stream * uOpacity;
  vec3 col = mix(uColor, vec3(1.0, 0.99, 0.96), clamp(r3 * 0.55 * (1.0 - along * 0.5), 0.0, 0.65));
  gl_FragColor = vec4(col * alpha, clamp(alpha, 0.0, 1.0));
}
`;

export class LightFx {
  constructor(scene) {
    this.scene = scene;
    this.group = new THREE.Group();
    this.group.name = "splat-studio-lights";
    this.scene.add(this.group);

    this.billboardGeom = new THREE.PlaneGeometry(1, 1);
    this.coneGeom = new THREE.ConeGeometry(1, 1, 32, 1, true);
    this.coneGeom.translate(0, -0.5, 0);
    this.bladeGeom = createTaperedBladeGeometry();

    this.items = [];
    this.lights = [];
    this.selectedId = null;
    this.selectRingHidden = false;
    this.lightBoost = 1.0;
    this.raySpeed = 1.0;

    // Reusable scratch vectors/quaternions (avoid per-frame GC)
    this._camDir = new THREE.Vector3();
    this._beamDir = new THREE.Vector3();

    // Selection indicator ring in glTF space
    const ringGeom = new THREE.RingGeometry(0.45, 0.56, 28);
    const ringMat = new THREE.MeshBasicMaterial({
      color: 0xf5a623,
      side: THREE.DoubleSide,
      depthTest: false,
      transparent: true,
      opacity: 0.9,
    });
    this.selectRing = new THREE.Mesh(ringGeom, ringMat);
    this.selectRing.renderOrder = 25;
    this.selectRing.visible = false;
    this.group.add(this.selectRing);

    // Dynamic PointLight pool for Lit PBR meshes
    this.pointLights = [];
    for (let i = 0; i < MAX_POINT_LIGHTS; i += 1) {
      const pl = new THREE.PointLight(0xffffff, 0, 22, 2);
      this.scene.add(pl);
      this.pointLights.push(pl);
    }
  }

  _clearItems() {
    for (const item of this.items) {
      this.group.remove(item.billboard);
      item.billboard.material.dispose();
      if (item.beamGroup) {
        this.group.remove(item.beamGroup);
        item.outerCone?.material.dispose();
        item.innerCone?.material.dispose();
        item.blades?.material.dispose();
      }
    }
    this.items = [];
  }

  setSelectedId(id) {
    this.selectedId = id || null;
  }

  setSelectRingHidden(hidden) {
    this.selectRingHidden = Boolean(hidden);
    if (this.selectRingHidden) {
      this.selectRing.visible = false;
    }
  }

  setAccentHex(hex) {
    if (Number.isFinite(hex)) {
      this.selectRing.material.color.setHex(hex);
    }
  }

  _buildBeamAssembly(light, baseColor, isHeadlight) {
    const beamGroup = new THREE.Group();
    const len = Math.max(1.5, Number(light.cone_length_m) || (isHeadlight ? 11 : 10));
    const angleRad = Math.max(0.1, Math.min(1.1, Number(light.cone_angle_rad) || 0.42));
    const rad = Math.tan(angleRad) * len;

    const outerMat = new THREE.ShaderMaterial({
      vertexShader: BEAM_VERT,
      fragmentShader: BEAM_CONE_FRAG,
      uniforms: {
        uColor: { value: baseColor.clone() },
        uOpacity: { value: 0.25 },
        uPhase: { value: 0 },
        uCore: { value: 0.0 },
      },
      transparent: true,
      depthWrite: false,
      depthTest: true,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    });
    const outerCone = new THREE.Mesh(this.coneGeom, outerMat);
    outerCone.scale.set(rad, len, rad);
    outerCone.renderOrder = 12;
    outerCone.frustumCulled = false;
    beamGroup.add(outerCone);

    const innerMat = new THREE.ShaderMaterial({
      vertexShader: BEAM_VERT,
      fragmentShader: BEAM_CONE_FRAG,
      uniforms: {
        uColor: { value: baseColor.clone() },
        uOpacity: { value: 0.42 },
        uPhase: { value: 0 },
        uCore: { value: 1.0 },
      },
      transparent: true,
      depthWrite: false,
      depthTest: true,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
    });
    const innerCone = new THREE.Mesh(this.coneGeom, innerMat);
    innerCone.scale.set(rad * 0.52, len * 0.92, rad * 0.52);
    innerCone.renderOrder = 12;
    innerCone.frustumCulled = false;
    beamGroup.add(innerCone);

    let blades = null;
    if (isHeadlight) {
      const bladeMat = new THREE.ShaderMaterial({
        vertexShader: BEAM_VERT,
        fragmentShader: BEAM_BLADE_FRAG,
        uniforms: {
          uColor: { value: baseColor.clone() },
          uOpacity: { value: 0.48 },
          uPhase: { value: 0 },
        },
        transparent: true,
        depthWrite: false,
        depthTest: true,
        blending: THREE.AdditiveBlending,
        side: THREE.DoubleSide,
      });
      blades = new THREE.Mesh(this.bladeGeom, bladeMat);
      blades.scale.set(rad * 0.92, len * 0.98, rad * 0.92);
      blades.renderOrder = 12;
      blades.frustumCulled = false;
      beamGroup.add(blades);
    }

    const dir = computeBeamDirectionGltf(light);
    this._beamDir.set(dir[0], dir[1], dir[2]).normalize();
    if (this._beamDir.dot(DOWN_VEC) < -0.9999) {
      beamGroup.quaternion.setFromAxisAngle(ANTIPARALLEL_AXIS, Math.PI);
    } else {
      beamGroup.quaternion.setFromUnitVectors(DOWN_VEC, this._beamDir);
    }

    this.group.add(beamGroup);
    return { beamGroup, outerCone, innerCone, blades };
  }

  configure(lights, lightBoost = 1.0, raySpeed = 1.0) {
    this._clearItems();
    this.lights = Array.isArray(lights) ? lights : [];
    this.lightBoost = Math.max(0.1, Math.min(3.0, Number(lightBoost) || 1.0));
    this.raySpeed =
      raySpeed != null && Number.isFinite(Number(raySpeed))
        ? Math.max(0.0, Math.min(4.0, Number(raySpeed)))
        : 1.0;

    for (const light of this.lights) {
      const kindMode = kindToMode(light);
      const isHeadlight = kindMode === 1;
      const isTaillight = kindMode === 3;
      const baseColor = new THREE.Color().setRGB(
        light.color_rgb?.[0] ?? 1,
        light.color_rgb?.[1] ?? 0.5,
        light.color_rgb?.[2] ?? 0.2,
      );

      const haloMat = new THREE.ShaderMaterial({
        vertexShader: BILLBOARD_VERT,
        fragmentShader: HALO_FRAG,
        uniforms: {
          uColor: { value: baseColor.clone() },
          uFactor: { value: 1.0 },
          uPhase: { value: 0.0 },
          uOpacity: { value: 0.85 },
          uKindMode: { value: kindMode },
        },
        transparent: true,
        depthWrite: false,
        depthTest: true,
        blending: THREE.AdditiveBlending,
        side: THREE.DoubleSide,
      });

      const billboard = new THREE.Mesh(this.billboardGeom, haloMat);
      const [gx, gy, gz] = cvToGltfPosition(light.position_cv);
      const basePos = new THREE.Vector3(gx, gy, gz);
      billboard.position.copy(basePos);
      billboard.renderOrder = 14;
      billboard.frustumCulled = false;
      billboard.userData.lightId = light.id;
      this.group.add(billboard);

      const haloSize = Math.max(0.5, Number(light.halo_size) || 2.5);
      const radiusM = Math.max(0.25, Number(light.radius_m) || 0.8);
      const baseScale = Math.max(0.55, radiusM * haloSize);

      let beam = null;
      if (light.cone) {
        beam = this._buildBeamAssembly(light, baseColor, isHeadlight);
        beam.beamGroup.position.copy(basePos);
      }

      this.items.push({
        light,
        basePos,
        baseColor,
        billboard,
        beamGroup: beam?.beamGroup || null,
        outerCone: beam?.outerCone || null,
        innerCone: beam?.innerCone || null,
        blades: beam?.blades || null,
        baseScale,
        haloSize,
        radiusM,
        isHeadlight,
        isTaillight,
      });
    }
  }

  update(camera, timeSec, loopDurationSec, dynoTargets, lightBoost, raySpeed) {
    const boostMul = Number.isFinite(Number(lightBoost))
      ? Math.max(0.1, Math.min(3.0, Number(lightBoost)))
      : this.lightBoost;
    const raySpeedMul =
      raySpeed != null && Number.isFinite(Number(raySpeed))
        ? Math.max(0.0, Math.min(4.0, Number(raySpeed)))
        : this.raySpeed;
    const targets = Array.isArray(dynoTargets)
      ? dynoTargets.filter(Boolean)
      : dynoTargets
        ? [dynoTargets]
        : [];
    const primaryTexData = targets[0]?.lightTex?.image?.data || null;
    let activeCount = 0;

    for (let i = 0; i < this.items.length; i += 1) {
      const item = this.items[i];
      const {
        light,
        basePos,
        billboard,
        beamGroup,
        outerCone,
        innerCone,
        blades,
        baseScale,
        haloSize,
        radiusM,
        isHeadlight,
        isTaillight,
      } = item;

      const factor = evalLightFactor(light, timeSec, loopDurationSec);
      const phase = evalLightPhase(light, timeSec, loopDurationSec);
      const rayPhase = evalRayPhase(light, timeSec, loopDurationSec, raySpeedMul);
      const wrappedRayPhase = wrapRadians(rayPhase);
      const visible = light.enabled !== false && factor > 0.001;
      billboard.visible = visible;
      if (beamGroup) beamGroup.visible = visible && Boolean(light.cone);

      if (visible) {
        this._camDir.subVectors(camera.position, basePos);
        const dist = Math.max(0.1, this._camDir.length());
        this._camDir.divideScalar(dist);

        // Pull slightly toward camera so emitters seated on surface depth aren't clipped.
        const haloBias = Math.min(dist * 0.1, Math.max(0.35, radiusM * 0.6));
        billboard.position.copy(basePos).addScaledVector(this._camDir, haloBias);
        billboard.quaternion.copy(camera.quaternion);

        const distFloor = dist * 0.048 * Math.sqrt(Math.max(0.5, haloSize));
        const pulseScale = 0.9 + 0.22 * Math.min(2.0, factor);
        const boostScale = 0.75 + 0.25 * Math.sqrt(boostMul);
        const s = Math.max(baseScale, distFloor) * pulseScale * boostScale;
        const aspectX = isHeadlight ? 1.55 : isTaillight ? 1.25 : 1.0;
        billboard.scale.set(s * aspectX, s, 1);

        const hu = billboard.material.uniforms;
        hu.uFactor.value = factor;
        hu.uPhase.value = wrapRadians(isHeadlight ? rayPhase : phase);
        hu.uOpacity.value = Math.min(1.85, (0.62 + 0.52 * factor) * boostMul);

        if (beamGroup) {
          const beamBias = Math.min(dist * 0.06, 0.35);
          beamGroup.position.copy(basePos).addScaledVector(this._camDir, beamBias);
          const rayInt = Math.max(0, Number(light.ray_intensity ?? 1.0));
          const kindScale = isHeadlight ? 1.0 : 0.62;
          const beamPower = factor * rayInt * boostMul * kindScale;

          outerCone.material.uniforms.uPhase.value = wrappedRayPhase;
          outerCone.material.uniforms.uOpacity.value = Math.min(0.65, 0.26 * beamPower);
          innerCone.material.uniforms.uPhase.value = wrappedRayPhase;
          innerCone.material.uniforms.uOpacity.value = Math.min(0.95, 0.44 * beamPower);
          if (blades) {
            blades.material.uniforms.uPhase.value = wrappedRayPhase;
            blades.material.uniforms.uOpacity.value = Math.min(1.0, 0.48 * beamPower);
          }
        }

        if (primaryTexData && activeCount < MAX_DYNO_LIGHTS) {
          const base0 = activeCount * 4;
          const base1 = (MAX_DYNO_LIGHTS + activeCount) * 4;
          primaryTexData[base0] = light.position_cv?.[0] ?? 0;
          primaryTexData[base0 + 1] = light.position_cv?.[1] ?? 0;
          primaryTexData[base0 + 2] = light.position_cv?.[2] ?? 10;
          primaryTexData[base0 + 3] = Math.max(0.5, radiusM * 1.45);

          const splatBoost = Math.max(0.05, factor * 0.62 * boostMul);
          primaryTexData[base1] = light.color_rgb?.[0] ?? 1;
          primaryTexData[base1 + 1] = light.color_rgb?.[1] ?? 0.5;
          primaryTexData[base1 + 2] = light.color_rgb?.[2] ?? 0.2;
          primaryTexData[base1 + 3] = splatBoost;
          activeCount += 1;
        }
      }

      if (i < MAX_POINT_LIGHTS) {
        const pl = this.pointLights[i];
        if (visible) {
          pl.position.copy(basePos);
          pl.color.copy(item.baseColor);
          pl.intensity = factor * 4.0 * boostMul;
          pl.distance = Math.max(12, radiusM * 14);
        } else {
          pl.intensity = 0;
        }
      }
    }

    for (let j = this.items.length; j < MAX_POINT_LIGHTS; j += 1) {
      this.pointLights[j].intensity = 0;
    }

    for (let t = 0; t < targets.length; t += 1) {
      const fx = targets[t];
      if (t > 0 && primaryTexData && fx.lightTex?.image?.data) {
        fx.lightTex.image.data.set(primaryTexData);
      }
      fx.uLightCount.value = activeCount;
      fx.lightTex.needsUpdate = true;
    }

    // Update selection ring facing camera
    const sel = this.selectRingHidden
      ? null
      : this.items.find((it) => it.light.id === this.selectedId);
    if (sel) {
      this.selectRing.visible = true;
      this.selectRing.position.copy(sel.billboard.position);
      this.selectRing.quaternion.copy(camera.quaternion);
      const rs = Math.max(0.65, sel.radiusM * 1.1);
      this.selectRing.scale.set(rs, rs, 1);
    } else {
      this.selectRing.visible = false;
    }
  }

  dispose() {
    this._clearItems();
    for (const pl of this.pointLights) {
      if (pl.parent) pl.parent.remove(pl);
    }
    this.selectRing.geometry?.dispose?.();
    this.selectRing.material?.dispose?.();
    this.billboardGeom.dispose();
    this.coneGeom.dispose();
    this.bladeGeom.dispose();
    if (this.group.parent) this.group.parent.remove(this.group);
  }
}
