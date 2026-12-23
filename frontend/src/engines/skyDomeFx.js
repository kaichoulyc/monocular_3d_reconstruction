import * as THREE from "three";

const SKY_DOME_RADIUS = 1800;

const SKY_VERT = /* glsl */ `
varying vec3 vRayDir;
void main() {
  vRayDir = position;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
}
`;

const SKY_FRAG = /* glsl */ `
uniform sampler2D uSkyTex;
uniform float uHasTex;
uniform float uFocalPx;
uniform vec2 uImageSize;
uniform float uHorizonBlend;
uniform vec3 uZenithColor;
uniform vec3 uHorizonColor;
uniform float uDriftPhase;
varying vec3 vRayDir;

void main() {
  vec3 dir = normalize(vRayDir);
  // Convert glTF Y-up ray (x, y, -z) into OpenCV forward (+z) ray (x, -y, -z).
  float zCv = -dir.z;
  float yCv = -dir.y;
  float xCv = dir.x;

  float tVert = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
  vec3 fallback = mix(uHorizonColor, uZenithColor, pow(tVert, 0.65));

  if (uHasTex < 0.5 || zCv <= 0.05) {
    gl_FragColor = vec4(fallback, 1.0);
    return;
  }

  vec2 uv;
  uv.x = (xCv / zCv) * (uFocalPx / max(uImageSize.x, 1.0)) + 0.5;
  uv.y = (yCv / zCv) * (uFocalPx / max(uImageSize.y, 1.0)) + 0.5;
  uv.x += uDriftPhase * 0.02;

  float edgeX = smoothstep(0.0, 0.12, uv.x) * smoothstep(1.0, 0.88, uv.x);
  float edgeY = smoothstep(0.0, 0.12, uv.y) * smoothstep(1.0, 0.88, uv.y);
  float inFrame = edgeX * edgeY;

  vec2 clampedUv = clamp(uv, vec2(0.002), vec2(0.998));
  vec3 texCol = texture2D(uSkyTex, clampedUv).rgb;
  float blend = mix(inFrame, 1.0, (1.0 - clamp(uHorizonBlend, 0.0, 1.0)) * 0.25);
  vec3 finalCol = mix(fallback, texCol, clamp(blend, 0.0, 1.0));
  gl_FragColor = vec4(finalCol, 1.0);
}
`;

export class SkyDomeFx {
  constructor(scene) {
    this.scene = scene;
    this.enabled = false;
    this.driftSpeed = 0;
    this.loader = new THREE.TextureLoader();
    this.loadToken = 0;
    this.currentUrl = null;
    this.texture = null;

    this.uniforms = {
      uSkyTex: { value: null },
      uHasTex: { value: 0 },
      uFocalPx: { value: 1000 },
      uImageSize: { value: new THREE.Vector2(1024, 1024) },
      uHorizonBlend: { value: 0.25 },
      uZenithColor: { value: new THREE.Color(0.04, 0.08, 0.14) },
      uHorizonColor: { value: new THREE.Color(0.08, 0.12, 0.18) },
      uDriftPhase: { value: 0 },
    };

    const geom = new THREE.SphereGeometry(SKY_DOME_RADIUS, 48, 32);
    const mat = new THREE.ShaderMaterial({
      vertexShader: SKY_VERT,
      fragmentShader: SKY_FRAG,
      uniforms: this.uniforms,
      side: THREE.BackSide,
      depthWrite: false,
      depthTest: true,
      fog: false,
    });
    this.mesh = new THREE.Mesh(geom, mat);
    this.mesh.name = "splat-studio-sky-dome";
    this.mesh.renderOrder = -10;
    this.mesh.visible = false;
    this.mesh.frustumCulled = false;
    this.scene.add(this.mesh);
  }

  configure(skyConfig, cameraMeta, baseUrl) {
    const enabled = Boolean(skyConfig?.enabled);
    this.enabled = enabled;
    this.driftSpeed = Number(skyConfig?.drift_speed) || 0;
    this.mesh.visible = enabled;

    const focal = Number(cameraMeta?.focal_px) || 1000;
    const hw = Array.isArray(cameraMeta?.image_hw)
      ? cameraMeta.image_hw
      : [1024, 1024];
    this.uniforms.uFocalPx.value = focal;
    this.uniforms.uImageSize.value.set(
      Math.max(1, Number(hw[1]) || 1024),
      Math.max(1, Number(hw[0]) || 1024),
    );
    this.uniforms.uHorizonBlend.value = Number(skyConfig?.horizon_blend ?? 0.25);

    const zCol = skyConfig?.zenith_rgb;
    if (Array.isArray(zCol) && zCol.length === 3) {
      this.uniforms.uZenithColor.value.setRGB(zCol[0], zCol[1], zCol[2]);
    }
    const hCol = skyConfig?.horizon_rgb;
    if (Array.isArray(hCol) && hCol.length === 3) {
      this.uniforms.uHorizonColor.value.setRGB(hCol[0], hCol[1], hCol[2]);
    }

    const rel = skyConfig?.texture_file;
    if (!enabled || !rel || !baseUrl) {
      if (!enabled) this.mesh.visible = false;
      return;
    }
    const nextUrl = baseUrl + rel;
    if (nextUrl === this.currentUrl && this.texture) {
      this.uniforms.uHasTex.value = 1;
      return;
    }
    const token = ++this.loadToken;
    this.currentUrl = nextUrl;
    this.loader.load(
      nextUrl,
      (tex) => {
        if (token !== this.loadToken) {
          tex.dispose();
          return;
        }
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.flipY = false;
        tex.wrapS = THREE.ClampToEdgeWrapping;
        tex.wrapT = THREE.ClampToEdgeWrapping;
        tex.minFilter = THREE.LinearFilter;
        tex.magFilter = THREE.LinearFilter;
        if (this.texture) this.texture.dispose();
        this.texture = tex;
        this.uniforms.uSkyTex.value = tex;
        this.uniforms.uHasTex.value = 1;
      },
      undefined,
      () => {
        if (token === this.loadToken) {
          this.uniforms.uHasTex.value = 0;
        }
      },
    );
  }

  update(camera, timeSec, loopDurationSec = 4.0) {
    if (!this.enabled) return;
    this.mesh.position.copy(camera.position);
    const omega = (2 * Math.PI) / Math.max(loopDurationSec, 0.5);
    this.uniforms.uDriftPhase.value =
      this.driftSpeed > 0 ? Math.sin(omega * timeSec) * this.driftSpeed : 0;
  }

  dispose() {
    this.loadToken += 1;
    if (this.mesh.parent) this.mesh.parent.remove(this.mesh);
    if (this.texture) {
      this.texture.dispose();
      this.texture = null;
    }
    this.mesh.geometry?.dispose?.();
    this.mesh.material?.dispose?.();
  }
}
