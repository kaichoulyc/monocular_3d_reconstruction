import * as THREE from "three";

export const WATER_MODE_TO_INT = {
  calm_lake: 0,
  rippling_river: 1,
  waterfall_cascade: 2,
};

/**
 * Pure helper evaluating dual-phase Make-It-Flow weights.
 * Guarantees wA + wB === 1.0 for every phase phi in [0, 1).
 */
export function dualPhaseWeights(tSec, loopDurationSec = 4.0, speed = 1.0) {
  const dur = Math.max(0.5, Number(loopDurationSec) || 4.0);
  const cycles = Math.max(1, Math.round(Number(speed) || 1));
  const rawA = (tSec * cycles) / dur;
  const phiA = rawA - Math.floor(rawA);
  const rawB = rawA + 0.5;
  const phiB = rawB - Math.floor(rawB);
  const wA = 1.0 - Math.abs(2.0 * phiA - 1.0);
  const wB = 1.0 - Math.abs(2.0 * phiB - 1.0);
  return { phiA, phiB, wA, wB };
}

const MIST_VERT = /* glsl */ `
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const MIST_FRAG = /* glsl */ `
uniform float uPhase;
uniform float uDensity;
uniform vec3 uColor;
uniform float uLayerSeed;
varying vec2 vUv;

float hash(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

float noise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash(i + vec2(0.0, 0.0)), hash(i + vec2(1.0, 0.0)), u.x),
    mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x),
    u.y
  );
}

float fbm(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  for (int i = 0; i < 4; i++) {
    v += a * noise(p);
    p *= 2.03;
    a *= 0.5;
  }
  return v;
}

void main() {
  // Periodic circular drift so looping MP4 exports have zero seam.
  vec2 drift = vec2(cos(uPhase), sin(uPhase) * 0.25) * 0.65;
  vec2 uv = vUv * vec2(4.0, 1.8) + drift + vec2(uLayerSeed * 3.1, uLayerSeed * 1.7);
  float n = fbm(uv);
  float vFade = smoothstep(0.0, 0.35, vUv.y) * smoothstep(1.0, 0.25, vUv.y);
  float hFade = smoothstep(0.0, 0.15, vUv.x) * smoothstep(1.0, 0.85, vUv.x);
  float alpha = smoothstep(0.28, 0.85, n) * vFade * hFade * uDensity;
  gl_FragColor = vec4(uColor, clamp(alpha, 0.0, 0.65));
}
`;

export class WaterFx {
  constructor(scene) {
    this.scene = scene;
    this.loader = new THREE.TextureLoader();
    this.loadToken = 0;
    this.currentFlowUrl = null;
    this.flowTexture = null;

    this.mistGroup = new THREE.Group();
    this.mistGroup.name = "splat-studio-mist";
    this.mistPlanes = [];
    this.mistConfig = { enabled: false, density: 0.35, speed: 1.0 };
    this._buildMistPlanes();
    this.scene.add(this.mistGroup);
  }

  _buildMistPlanes() {
    const geom = new THREE.PlaneGeometry(1, 1);
    for (let i = 0; i < 3; i += 1) {
      const mat = new THREE.ShaderMaterial({
        vertexShader: MIST_VERT,
        fragmentShader: MIST_FRAG,
        uniforms: {
          uPhase: { value: 0 },
          uDensity: { value: 0.3 },
          uColor: { value: new THREE.Color(0.82, 0.86, 0.9) },
          uLayerSeed: { value: i + 1 },
        },
        transparent: true,
        depthWrite: false,
        side: THREE.DoubleSide,
      });
      const mesh = new THREE.Mesh(geom, mat);
      mesh.renderOrder = 8 + i;
      mesh.visible = false;
      this.mistGroup.add(mesh);
      this.mistPlanes.push(mesh);
    }
  }

  configureFlow(waterConfig, baseUrl, dynoTargets) {
    const enabled = Boolean(waterConfig?.enabled);
    const modeInt = WATER_MODE_TO_INT[waterConfig?.preset] ?? 1;
    for (const fx of dynoTargets) {
      if (!fx) continue;
      fx.uWaterEnabled.value = enabled ? 1.0 : 0.0;
      fx.uWaterMode.value = modeInt;
      fx.uWaterSpeed.value = Number(waterConfig?.speed ?? 1.0);
      fx.uWaterAmp.value = Number(waterConfig?.amplitude ?? 0.5);
      fx.uWaterAdvection.value = Number(waterConfig?.advection_blend ?? 0.75);
      fx.uWaterShimmer.value = Number(waterConfig?.shimmer ?? 0.35);
    }

    const rel = waterConfig?.flow_map_file;
    if (!enabled || !rel || !baseUrl) return;
    const cacheBust = waterConfig?._rev ? `?v=${waterConfig._rev}` : "";
    const url = baseUrl + rel + cacheBust;
    if (url === this.currentFlowUrl && this.flowTexture) {
      for (const fx of dynoTargets) {
        if (fx) fx.uFlowTex.value = this.flowTexture;
      }
      return;
    }

    const token = ++this.loadToken;
    this.currentFlowUrl = url;
    this.loader.load(url, (tex) => {
      if (token !== this.loadToken) {
        tex.dispose();
        return;
      }
      tex.flipY = false;
      tex.wrapS = THREE.ClampToEdgeWrapping;
      tex.wrapT = THREE.ClampToEdgeWrapping;
      tex.minFilter = THREE.LinearFilter;
      tex.magFilter = THREE.LinearFilter;
      tex.generateMipmaps = false;
      if (this.flowTexture) this.flowTexture.dispose();
      this.flowTexture = tex;
      for (const fx of dynoTargets) {
        if (fx) fx.uFlowTex.value = tex;
      }
    });
  }

  configureMist(mistConfig, cameraMeta) {
    this.mistConfig = mistConfig || { enabled: false };
    const enabled = Boolean(this.mistConfig.enabled);
    const zNear = Math.max(5, Number(this.mistConfig.depth_near_m) || 15);
    const zFar = Math.max(zNear + 8, Number(this.mistConfig.depth_far_m) || 90);
    const yOff = Number(this.mistConfig.height_offset_m) || 0;
    const c = this.mistConfig.color_rgb || [0.82, 0.86, 0.9];
    const fovRad = ((Number(cameraMeta?.fov_y_deg) || 40) * Math.PI) / 180;
    const aspect =
      cameraMeta?.image_hw?.length === 2
        ? cameraMeta.image_hw[1] / Math.max(1, cameraMeta.image_hw[0])
        : 1.77;

    for (let i = 0; i < this.mistPlanes.length; i += 1) {
      const plane = this.mistPlanes[i];
      plane.visible = enabled;
      if (!enabled) continue;
      const frac = (i + 0.35) / this.mistPlanes.length;
      const z = zNear + (zFar - zNear) * frac;
      const visH = 2 * z * Math.tan(fovRad * 0.5);
      const visW = visH * aspect;
      plane.position.set(0, yOff + visH * 0.04 * (i - 1), -z);
      plane.scale.set(visW * 1.35, visH * 0.38, 1);
      plane.material.uniforms.uColor.value.setRGB(c[0], c[1], c[2]);
      plane.material.uniforms.uDensity.value =
        (Number(this.mistConfig.density) || 0.35) * (0.45 + 0.25 * frac);
    }
  }

  update(timeSec, loopDurationSec = 4.0) {
    if (!this.mistConfig?.enabled) return;
    const dur = Math.max(0.5, Number(loopDurationSec) || 4.0);
    const cycles = Math.max(1, Math.round(Number(this.mistConfig.speed) || 1));
    const twoPi = Math.PI * 2;
    const phase = ((((twoPi * cycles * timeSec) / dur) % twoPi) + twoPi) % twoPi;
    for (const plane of this.mistPlanes) {
      plane.material.uniforms.uPhase.value = phase;
    }
  }

  dispose() {
    this.loadToken += 1;
    if (this.flowTexture) {
      this.flowTexture.dispose();
      this.flowTexture = null;
    }
    for (const plane of this.mistPlanes) {
      plane.material?.dispose?.();
    }
    if (this.mistPlanes[0]) {
      this.mistPlanes[0].geometry?.dispose?.();
    }
    if (this.mistGroup.parent) this.mistGroup.parent.remove(this.mistGroup);
  }
}
