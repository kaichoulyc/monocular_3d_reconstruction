import * as THREE from "three";
import { MAX_DYNO_LIGHTS } from "./splatEffectsDyno.js";

const MAX_POINT_LIGHTS = 4;

/**
 * Evaluate deterministic, exactly periodic animation boost for a light emitter.
 * Guarantees `evalLightFactor(l, 0, T) === evalLightFactor(l, T, T)`.
 */
export function evalLightFactor(light, timeSec, loopDurationSec = 4.0) {
  if (!light || light.enabled === false) return 0;
  const dur = Math.max(0.5, Number(loopDurationSec) || 4.0);
  const cycles = Math.max(1, Math.round(Number(light.speed) || 1));
  const omega = (2 * Math.PI * cycles) / dur;
  const p = Number(light.phase) || 0;
  const amp = Number(light.amplitude) || 0;
  const base = Number(light.intensity) || 1;
  const t = timeSec;

  switch (light.preset) {
    case "lantern_flicker": {
      const wave =
        0.55 * Math.sin(omega * t + p) +
        0.30 * Math.sin(2 * omega * t + 2.1 * p) +
        0.15 * Math.sin(3 * omega * t + 3.7 * p);
      return Math.max(0, base * (1 + amp * wave));
    }
    case "headlight_flare": {
      const shimmer =
        0.7 * Math.sin(omega * t + p) + 0.3 * Math.cos(2 * omega * t - p);
      return Math.max(0, base * (1 + amp * shimmer));
    }
    case "taillight_glow":
      return Math.max(0, base * (1 + amp * Math.sin(omega * t + p)));
    case "streetlight_shimmer": {
      const twinkle = 0.65 * Math.sin(omega * t + p) + 0.35 * Math.sin(3 * omega * t + p);
      return Math.max(0, base * (1 + amp * twinkle));
    }
    case "traffic_blink": {
      const s = 0.5 + 0.5 * Math.sin(omega * t + p);
      const pulse = s * s * (3 - 2 * s);
      return Math.max(0, base * (1 - amp + amp * 1.4 * pulse));
    }
    case "steady":
    default:
      return Math.max(0, base);
  }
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

function createHaloTexture(flareStreak = false) {
  const size = 128;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d");
  const c = size / 2;

  const grad = ctx.createRadialGradient(c, c, 0, c, c, c);
  grad.addColorStop(0.0, "rgba(255,255,255,0.95)");
  grad.addColorStop(0.18, "rgba(255,255,255,0.55)");
  grad.addColorStop(0.45, "rgba(255,255,255,0.16)");
  grad.addColorStop(1.0, "rgba(255,255,255,0.0)");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);

  if (flareStreak) {
    const streak = ctx.createLinearGradient(0, c, size, c);
    streak.addColorStop(0.0, "rgba(255,255,255,0.0)");
    streak.addColorStop(0.35, "rgba(255,255,255,0.22)");
    streak.addColorStop(0.5, "rgba(255,255,255,0.65)");
    streak.addColorStop(0.65, "rgba(255,255,255,0.22)");
    streak.addColorStop(1.0, "rgba(255,255,255,0.0)");
    ctx.fillStyle = streak;
    ctx.fillRect(0, c - 4, size, 8);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

const CONE_VERT = /* glsl */ `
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

const CONE_FRAG = /* glsl */ `
uniform vec3 uColor;
uniform float uOpacity;
varying vec2 vUv;
varying vec3 vNormalView;
varying vec3 vViewPos;
void main() {
  float lengthFade = pow(clamp(vUv.y, 0.0, 1.0), 1.75);
  vec3 v = normalize(vViewPos);
  float edge = pow(abs(dot(normalize(vNormalView), v)), 1.6);
  float alpha = lengthFade * edge * uOpacity;
  gl_FragColor = vec4(uColor * alpha, alpha);
}
`;

export class LightFx {
  constructor(scene) {
    this.scene = scene;
    this.group = new THREE.Group();
    this.group.name = "splat-studio-lights";
    this.scene.add(this.group);

    this.haloTex = createHaloTexture(false);
    this.flareTex = createHaloTexture(true);
    this.coneGeom = new THREE.ConeGeometry(1, 1, 20, 1, true);
    this.coneGeom.translate(0, -0.5, 0);

    this.items = [];
    this.lights = [];
    this.selectedId = null;
    this.selectRingHidden = false;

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
      const pl = new THREE.PointLight(0xffffff, 0, 18, 2);
      this.scene.add(pl);
      this.pointLights.push(pl);
    }
  }

  _clearItems() {
    for (const item of this.items) {
      this.group.remove(item.sprite);
      item.sprite.material.dispose();
      if (item.cone) {
        this.group.remove(item.cone);
        item.cone.material.dispose();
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

  configure(lights) {
    this._clearItems();
    this.lights = Array.isArray(lights) ? lights : [];
    for (const light of this.lights) {
      const isFlare = light.kind === "headlight";
      const mat = new THREE.SpriteMaterial({
        map: isFlare ? this.flareTex : this.haloTex,
        color: new THREE.Color().setRGB(
          light.color_rgb?.[0] ?? 1,
          light.color_rgb?.[1] ?? 0.5,
          light.color_rgb?.[2] ?? 0.2,
        ),
        blending: THREE.AdditiveBlending,
        depthWrite: false,
        depthTest: true,
        transparent: true,
        opacity: 0.55,
      });
      const sprite = new THREE.Sprite(mat);
      const [gx, gy, gz] = cvToGltfPosition(light.position_cv);
      sprite.position.set(gx, gy, gz);
      const baseScale = Math.max(0.25, (light.radius_m || 0.8) * (light.halo_size || 2));
      sprite.scale.set(isFlare ? baseScale * 1.45 : baseScale, baseScale, 1);
      sprite.userData.lightId = light.id;
      this.group.add(sprite);

      let cone = null;
      if (light.cone) {
        const coneMat = new THREE.ShaderMaterial({
          vertexShader: CONE_VERT,
          fragmentShader: CONE_FRAG,
          uniforms: {
            uColor: {
              value: new THREE.Color().setRGB(
                light.color_rgb?.[0] ?? 1,
                light.color_rgb?.[1] ?? 0.95,
                light.color_rgb?.[2] ?? 0.85,
              ),
            },
            uOpacity: { value: 0.14 },
          },
          transparent: true,
          depthWrite: false,
          blending: THREE.AdditiveBlending,
          side: THREE.DoubleSide,
        });
        cone = new THREE.Mesh(this.coneGeom, coneMat);
        const len = Math.max(1, Number(light.cone_length_m) || 6);
        const rad = Math.tan(Number(light.cone_angle_rad) || 0.35) * len;
        cone.scale.set(rad, len, rad);
        cone.position.set(gx, gy, gz);
        // Streetlights point straight down (-Y); headlights point toward camera (+Z).
        if (light.kind === "headlight") {
          cone.rotation.x = Math.PI * 0.5;
        }
        this.group.add(cone);
      }

      this.items.push({ light, sprite, cone, baseScale, isFlare });
    }
  }

  update(camera, timeSec, loopDurationSec, dynoFx) {
    const texData = dynoFx?.lightTex?.image?.data;
    let activeCount = 0;

    for (let i = 0; i < this.items.length; i += 1) {
      const item = this.items[i];
      const { light, sprite, cone, baseScale, isFlare } = item;
      const factor = evalLightFactor(light, timeSec, loopDurationSec);
      const visible = light.enabled !== false && factor > 0.001;
      sprite.visible = visible;
      if (cone) cone.visible = visible && Boolean(light.cone);

      if (visible) {
        sprite.material.opacity = Math.min(0.95, 0.28 + 0.30 * factor);
        const s = baseScale * (0.88 + 0.16 * factor);
        sprite.scale.set(isFlare ? s * 1.45 : s, s, 1);
        if (cone) {
          cone.material.uniforms.uOpacity.value = Math.min(0.32, 0.09 * factor);
        }
        if (texData && activeCount < MAX_DYNO_LIGHTS) {
          const base0 = activeCount * 4;
          const base1 = (MAX_DYNO_LIGHTS + activeCount) * 4;
          texData[base0] = light.position_cv?.[0] ?? 0;
          texData[base0 + 1] = light.position_cv?.[1] ?? 0;
          texData[base0 + 2] = light.position_cv?.[2] ?? 10;
          texData[base0 + 3] = Math.max(0.2, light.radius_m || 0.8);

          const boost = Math.max(0, (factor - 0.5) * 0.22);
          texData[base1] = light.color_rgb?.[0] ?? 1;
          texData[base1 + 1] = light.color_rgb?.[1] ?? 0.5;
          texData[base1 + 2] = light.color_rgb?.[2] ?? 0.2;
          texData[base1 + 3] = boost;
          activeCount += 1;
        }
      }

      if (i < MAX_POINT_LIGHTS) {
        const pl = this.pointLights[i];
        if (visible) {
          pl.position.copy(sprite.position);
          pl.color.copy(sprite.material.color);
          pl.intensity = factor * 2.4;
          pl.distance = Math.max(8, (light.radius_m || 1) * 10);
        } else {
          pl.intensity = 0;
        }
      }
    }

    for (let j = this.items.length; j < MAX_POINT_LIGHTS; j += 1) {
      this.pointLights[j].intensity = 0;
    }

    if (dynoFx) {
      dynoFx.uLightCount.value = activeCount;
      dynoFx.lightTex.needsUpdate = true;
    }

    // Update selection ring facing camera
    const sel = this.selectRingHidden
      ? null
      : this.items.find((it) => it.light.id === this.selectedId);
    if (sel) {
      this.selectRing.visible = true;
      this.selectRing.position.copy(sel.sprite.position);
      this.selectRing.quaternion.copy(camera.quaternion);
      const rs = Math.max(0.5, sel.light.radius_m || 0.8);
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
    this.coneGeom.dispose();
    this.haloTex.dispose();
    this.flareTex.dispose();
    if (this.group.parent) this.group.parent.remove(this.group);
  }
}
