import { SparkRenderer, SplatMesh } from "@sparkjsdev/spark";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";

const statusEl = document.getElementById("status");
const objListEl = document.getElementById("object-list");
const wireframeEl = document.getElementById("wireframe-toggle");
const brightnessEl = document.getElementById("brightness-slider");
const resetBtn = document.getElementById("reset-camera");
const modeButtons = Array.from(
  document.querySelectorAll("#mode-buttons button"),
);
const shadingButtons = Array.from(
  document.querySelectorAll("#shading-buttons button"),
);

const params = new URLSearchParams(window.location.search);
const sceneUrl = params.get("scene") || "/scene/scene.json";
const baseUrl = sceneUrl.slice(0, sceneUrl.lastIndexOf("/") + 1);

const renderer = new THREE.WebGLRenderer({ antialias: false });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NoToneMapping;
document.getElementById("viewport").appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b0d12);

const camera = new THREE.PerspectiveCamera(
  45,
  window.innerWidth / window.innerHeight,
  0.1,
  5000,
);
camera.position.set(0, 0, 0);

const spark = new SparkRenderer({ renderer });
scene.add(spark);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;

const hemiLight = new THREE.HemisphereLight(0xffffff, 0x334155, 1.0);
scene.add(hemiLight);
const dirLight = new THREE.DirectionalLight(0xffffff, 0.45);
dirLight.position.set(2, 6, 4);
scene.add(dirLight);

const state = {
  mode: "hybrid",
  shading: "unlit",
  brightness: 1.0,
  wireframe: false,
  streetMesh: null,
  fusedMesh: null,
  fusedPly: null,
  fusedPromise: null,
  objects: [],
  defaultTarget: new THREE.Vector3(0, 0, -20),
  defaultFov: 45,
};

function setStatus(msg) {
  statusEl.textContent = msg;
}

function applyMode() {
  const showStreet = state.mode === "hybrid" || state.mode === "street";
  const showFused = state.mode === "fused";
  const showMeshes = state.mode === "hybrid" || state.mode === "meshes";
  if (state.streetMesh) state.streetMesh.visible = showStreet;
  if (state.fusedMesh) state.fusedMesh.visible = showFused;
  for (const item of state.objects) {
    item.root.visible = showMeshes && item.enabled;
  }
  for (const btn of modeButtons) {
    btn.classList.toggle("active", btn.dataset.mode === state.mode);
  }
}

function prepareMeshMaterials(root) {
  const maxAniso = renderer.capabilities.getMaxAnisotropy();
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
      ? base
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

function applyShading() {
  const useUnlit = state.shading === "unlit";
  hemiLight.intensity = state.brightness;
  dirLight.intensity = 0.45 * state.brightness;
  for (const btn of shadingButtons) {
    btn.classList.toggle("active", btn.dataset.shading === state.shading);
  }
  for (const item of state.objects) {
    item.root.traverse((node) => {
      if (!node.isMesh || !node.userData.unlitMat) return;
      const mat = useUnlit ? node.userData.unlitMat : node.userData.litMat;
      mat.wireframe = state.wireframe;
      if (useUnlit && mat.color) {
        mat.color.setScalar(state.brightness);
      }
      node.material = mat;
    });
  }
}

function applyWireframe(enabled) {
  state.wireframe = enabled;
  applyShading();
}

function resetCamera() {
  camera.fov = state.defaultFov;
  camera.position.set(0, 0, 0);
  controls.target.copy(state.defaultTarget);
  camera.updateProjectionMatrix();
  controls.update();
}

function renderObjectToggle(item) {
  const label = document.createElement("label");
  label.className = "obj-item";
  const cb = document.createElement("input");
  cb.type = "checkbox";
  cb.checked = item.enabled;
  cb.addEventListener("change", () => {
    item.enabled = cb.checked;
    applyMode();
  });
  const text = document.createElement("span");
  text.textContent = `${item.id} (${item.label}, ${item.depth_m.toFixed(1)}m)`;
  label.appendChild(cb);
  label.appendChild(text);
  objListEl.appendChild(label);
}

async function loadSplat(relPath) {
  const url = baseUrl + relPath;
  const mesh = new SplatMesh({ url });
  // OpenCV (x right, y down, z fwd) -> glTF Y-up (x right, y up, -z fwd).
  mesh.quaternion.set(1, 0, 0, 0);
  scene.add(mesh);
  await mesh.initialized;
  return mesh;
}

async function ensureFusedLoaded() {
  if (state.fusedMesh || !state.fusedPly) return;
  if (!state.fusedPromise) {
    setStatus(`Loading ${state.fusedPly}…`);
    state.fusedPromise = loadSplat(state.fusedPly)
      .then((mesh) => {
        state.fusedMesh = mesh;
        applyMode();
        setStatus(
          `Ready — ${state.objects.length} GLB mesh(es) + Full-SH 3DGS street`,
        );
      })
      .catch((err) => {
        state.fusedPromise = null;
        console.error(`Failed loading ${state.fusedPly}:`, err);
        setStatus(`Error: ${err.message}`);
      });
  }
  await state.fusedPromise;
}

async function loadScene() {
  setStatus(`Loading ${sceneUrl}…`);
  const resp = await fetch(sceneUrl);
  if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${sceneUrl}`);
  const manifest = await resp.json();

  const cam = manifest.camera || {};
  state.defaultFov = Number(cam.fov_y_deg) || 45;
  const pivotZ = Number(cam.pivot_depth_m) || 20;
  state.defaultTarget.set(0, 0, -pivotZ);
  resetCamera();

  state.fusedPly = manifest.fused_ply || null;
  const fusedBtn = modeButtons.find((b) => b.dataset.mode === "fused");
  if (fusedBtn) fusedBtn.disabled = !state.fusedPly;

  if (manifest.street_ply) {
    setStatus(`Loading ${manifest.street_ply}…`);
    state.streetMesh = await loadSplat(manifest.street_ply);
  }

  const loader = new GLTFLoader();
  const objs = Array.isArray(manifest.objects) ? manifest.objects : [];
  for (const entry of objs) {
    try {
      const gltf = await loader.loadAsync(baseUrl + entry.glb_file);
      const root = gltf.scene;
      prepareMeshMaterials(root);
      scene.add(root);
      const item = {
        id: entry.id,
        label: entry.label || "object",
        depth_m: Number(entry.depth_m) || 0,
        enabled: entry.visible !== false,
        root,
      };
      state.objects.push(item);
      renderObjectToggle(item);
    } catch (err) {
      console.error(`Failed loading ${entry.glb_file}:`, err);
    }
  }
  applyMode();
  state.wireframe = wireframeEl.checked;
  applyShading();
  setStatus(
    `Ready — ${state.objects.length} GLB mesh(es) + Full-SH 3DGS street`,
  );
}

for (const btn of modeButtons) {
  btn.addEventListener("click", () => {
    state.mode = btn.dataset.mode;
    applyMode();
    if (state.mode === "fused") {
      ensureFusedLoaded();
    }
  });
}
for (const btn of shadingButtons) {
  btn.addEventListener("click", () => {
    state.shading = btn.dataset.shading;
    applyShading();
  });
}
wireframeEl.addEventListener("change", () =>
  applyWireframe(wireframeEl.checked),
);
brightnessEl.addEventListener("input", () => {
  state.brightness = Number(brightnessEl.value);
  applyShading();
});
resetBtn.addEventListener("click", resetCamera);

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

let frames = 0;
let lastFpsTime = performance.now();
function animate() {
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
  frames += 1;
  const now = performance.now();
  if (now - lastFpsTime > 1000) {
    const fps = ((frames * 1000) / (now - lastFpsTime)).toFixed(0);
    if (statusEl.textContent.startsWith("Ready")) {
      statusEl.textContent = `Ready — ${state.objects.length} GLB mesh(es) | ${fps} FPS`;
    }
    frames = 0;
    lastFpsTime = now;
  }
}

animate();
loadScene().catch((err) => {
  console.error(err);
  setStatus(`Error: ${err.message}`);
});
