import * as THREE from "three";
import { describe, expect, it } from "vitest";
import {
  CameraRig,
  computePhotoFovYDeg,
  DEFAULT_GLOBE_DISTANCE,
  MAX_GLOBE_DISTANCE,
  MIN_GLOBE_DISTANCE,
} from "../src/scene/CameraRig";
import { computeScreenClusters } from "../src/scene/Clustering";
import { EarthLayer } from "../src/scene/EarthLayer";
import {
  globeEulerForLatLon,
  latLonToVec3,
  vec3ToLatLon,
} from "../src/scene/geo";
import type { EarthDotsData } from "../src/data/earthDots";
import type { PlaceEntry } from "../src/types/manifest";
import type { SceneEvalState } from "../src/types/state";

const DEG2RAD = Math.PI / 180;

function makePlace(
  id: string,
  name: string,
  region: string,
  lat: number,
  lon: number,
): PlaceEntry {
  return {
    id,
    name,
    region,
    lat,
    lon,
    photos: [
      {
        id: `${id}-p1`,
        title: `${name} 1`,
        width: 1024,
        height: 768,
        focal_px: 920.5,
        mini_cloud: `places/${id}/p1_mini.glp1`,
        full_cloud: `places/${id}/p1_full.glp1`,
        hybrid: null,
      },
    ],
  };
}

function makeEvalState(overrides: Partial<SceneEvalState> = {}): SceneEvalState {
  return {
    level: "globe",
    phase: "globe",
    timeSec: 0,
    backdropBlend: 1,
    bgHex: "#08080a",
    hideChrome: false,
    earthVisible: true,
    earthFrozen: false,
    earthDimFactor: 0,
    globeRotLatDeg: 35,
    globeRotLonDeg: 135.7,
    globeDistance: DEFAULT_GLOBE_DISTANCE,
    showArcs: true,
    showBeacons: true,
    containerVisible: false,
    containerOpacity: 0,
    mergeProgress: 0,
    collapseProgress: 0,
    fullVisible: false,
    fullOpacity: 0,
    livingShiftEnabled: true,
    impactRippleActive: false,
    activePlaceId: null,
    activePhotoId: null,
    cameraArcDeg: 0,
    ...overrides,
  };
}

function makeTestDots(count = 16): EarthDotsData {
  const positions = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    const lat = -60 + (120 * i) / Math.max(1, count - 1);
    const lon = -150 + (300 * i) / Math.max(1, count - 1);
    const v = latLonToVec3(lat, lon, 1);
    positions[i * 3] = v.x;
    positions[i * 3 + 1] = v.y;
    positions[i * 3 + 2] = v.z;
  }
  return { version: 1, count, flags: 0, positions };
}

describe("geo math", () => {
  it("matches exact spherical coordinate parity formula", () => {
    const cases: Array<[number, number, number]> = [
      [0, 0, 1],
      [35.0037, 135.7785, 1],
      [-33.8688, 151.2093, 1.25],
      [40.7128, -74.006, 0.8],
      [-54.8019, -68.303, 1],
    ];
    for (const [lat, lon, r] of cases) {
      const phi = (90 - lat) * DEG2RAD;
      const theta = (lon + 180) * DEG2RAD;
      const expectedX = -r * Math.sin(phi) * Math.cos(theta);
      const expectedY = r * Math.cos(phi);
      const expectedZ = r * Math.sin(phi) * Math.sin(theta);

      const v = latLonToVec3(lat, lon, r);
      expect(v.x).toBeCloseTo(expectedX, 6);
      expect(v.y).toBeCloseTo(expectedY, 6);
      expect(v.z).toBeCloseTo(expectedZ, 6);
    }
  });

  it("round-trips latLonToVec3 and vec3ToLatLon across poles, equator, and S/W", () => {
    const coords: Array<[number, number]> = [
      [90, 0],
      [-90, 0],
      [0, 0],
      [0, -90],
      [0, 90],
      [0, 180],
      [35.0037, 135.7785],
      [-33.8688, -70.6693],
      [-22.9068, -43.1729],
      [51.5074, -0.1278],
    ];

    for (const [lat, lon] of coords) {
      const v = latLonToVec3(lat, lon, 1);
      expect(v.length()).toBeCloseTo(1, 5);
      const rt = vec3ToLatLon(v);
      expect(rt.lat).toBeCloseTo(lat, 4);
      if (Math.abs(lat) < 89.99) {
        if (Math.abs(lon) === 180) {
          expect(Math.abs(rt.lon)).toBeCloseTo(180, 4);
        } else {
          expect(rt.lon).toBeCloseTo(lon, 4);
        }
      }
    }
  });

  it("globeEulerForLatLon rotates any coordinate to face +Z", () => {
    const targets: Array<[number, number]> = [
      [0, 0],
      [35.0037, 135.7785],
      [-33.8688, -70.6693],
      [48.8566, 2.3522],
      [40.7128, -74.006],
    ];
    for (const [lat, lon] of targets) {
      const euler = globeEulerForLatLon(lat, lon);
      const v = latLonToVec3(lat, lon, 1).applyEuler(euler);
      expect(v.x).toBeCloseTo(0, 5);
      expect(v.y).toBeCloseTo(0, 5);
      expect(v.z).toBeCloseTo(1, 5);
    }
  });
});

describe("computeScreenClusters", () => {
  const japanPlaces: PlaceEntry[] = [
    makePlace("kyoto-gion", "Kyoto — Gion", "Japan", 35.0037, 135.7785),
    makePlace(
      "kyoto-arashiyama",
      "Kyoto — Arashiyama",
      "Japan",
      35.0094,
      135.6668,
    ),
    makePlace("osaka-dotonbori", "Osaka — Dotonbori", "Japan", 34.6687, 135.5013),
  ];

  const viewport = { width: 1280, height: 720 };

  function makeGlobeMatrixCenteredAt(lat: number, lon: number): THREE.Matrix4 {
    const obj = new THREE.Object3D();
    obj.rotation.copy(globeEulerForLatLon(lat, lon));
    obj.updateMatrixWorld(true);
    return obj.matrixWorld.clone();
  }

  it("groups 3 nearby Japan spots into JAPAN · 3 at DEFAULT_GLOBE_DISTANCE (3.7)", () => {
    const globeMatrix = makeGlobeMatrixCenteredAt(34.9, 135.65);
    const camera = new THREE.PerspectiveCamera(42, 1280 / 720, 0.05, 50);
    camera.position.set(0, 0, DEFAULT_GLOBE_DISTANCE);
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld(true);

    const markers = computeScreenClusters(
      japanPlaces,
      globeMatrix,
      camera,
      viewport,
      56,
    );
    expect(markers).toHaveLength(1);
    expect(markers[0]?.kind).toBe("cluster");
    expect(markers[0]?.label).toBe("JAPAN · 3");
    expect(markers[0]?.count).toBe(3);
    expect(markers[0]?.places.map((p) => p.id)).toEqual([
      "kyoto-arashiyama",
      "kyoto-gion",
      "osaka-dotonbori",
    ]);
  });

  it("separates the 3 Japan spots into distinct place markers at distance 1.40", () => {
    const globeMatrix = makeGlobeMatrixCenteredAt(34.9, 135.65);
    const camera = new THREE.PerspectiveCamera(42, 1280 / 720, 0.05, 50);
    camera.position.set(0, 0, 1.4);
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld(true);

    const markers = computeScreenClusters(
      japanPlaces,
      globeMatrix,
      camera,
      viewport,
      56,
    );
    expect(markers).toHaveLength(3);
    expect(markers.every((m) => m.kind === "place")).toBe(true);
    expect(markers.map((m) => m.id).sort()).toEqual([
      "kyoto-arashiyama",
      "kyoto-gion",
      "osaka-dotonbori",
    ]);
  });

  it("culls back-hemisphere places from visible markers", () => {
    const globeMatrix = makeGlobeMatrixCenteredAt(35.0, 135.7);
    const camera = new THREE.PerspectiveCamera(42, 1280 / 720, 0.05, 50);
    camera.position.set(0, 0, 2.75);
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld(true);

    // Antipode of (35, 135.7) is approximately (-35, -44.3)
    const places: PlaceEntry[] = [
      makePlace("front", "Front Spot", "Japan", 35.0, 135.7),
      makePlace("back", "Back Spot", "Brazil", -35.0, -44.3),
    ];

    const markers = computeScreenClusters(
      places,
      globeMatrix,
      camera,
      viewport,
      56,
    );
    expect(markers).toHaveLength(1);
    expect(markers[0]?.id).toBe("front");
    expect(markers[0]?.opacity).toBeCloseTo(1, 3);
  });
});

describe("CameraRig", () => {
  it("re-exports computePhotoFovYDeg and keeps fov_y invariant across aspect ratios", () => {
    const expected = (2 * Math.atan(384 / 920.5) * 180) / Math.PI;
    expect(computePhotoFovYDeg(768, 920.5)).toBeCloseTo(expected, 6);

    const rig = new CameraRig();
    const photo = { width: 1024, height: 768, focal_px: 920.5 };
    rig.setActivePhoto(photo);

    const fullState = makeEvalState({
      level: "full",
      phase: "full",
      cameraArcDeg: 0,
    });

    rig.setViewport(1920, 1080);
    rig.applyDeterministicPose(fullState);
    expect(rig.camera.fov).toBeCloseTo(expected, 6);
    expect(rig.camera.aspect).toBeCloseTo(16 / 9, 5);
    expect(rig.camera.position.length()).toBeCloseTo(0, 5);

    rig.setViewport(1080, 1920);
    rig.applyDeterministicPose(fullState);
    expect(rig.camera.fov).toBeCloseTo(expected, 6);
    expect(rig.camera.aspect).toBeCloseTo(9 / 16, 5);
    expect(rig.camera.position.length()).toBeCloseTo(0, 5);
  });

  it("clamps globe zoom distance to [1.35, 4.6]", () => {
    expect(MIN_GLOBE_DISTANCE).toBe(1.35);
    expect(MAX_GLOBE_DISTANCE).toBe(4.6);
    expect(DEFAULT_GLOBE_DISTANCE).toBe(3.7);
    const rig = new CameraRig();
    rig.setGlobeTarget(35, 135, 0.5);
    expect(rig.getGlobeState().distance).toBe(MIN_GLOBE_DISTANCE);

    rig.setGlobeTarget(35, 135, 10);
    expect(rig.getGlobeState().distance).toBe(MAX_GLOBE_DISTANCE);

    rig.zoomGlobeBy(-2000);
    expect(rig.getGlobeState().distance).toBe(MIN_GLOBE_DISTANCE);

    rig.zoomGlobeBy(2000);
    expect(rig.getGlobeState().distance).toBe(MAX_GLOBE_DISTANCE);
  });

  it("computes a cluster zoom target that centers and separates tight clusters", () => {
    const places: PlaceEntry[] = [
      makePlace("kyoto-gion", "Kyoto — Gion", "Japan", 35.0037, 135.7785),
      makePlace(
        "kyoto-arashiyama",
        "Kyoto — Arashiyama",
        "Japan",
        35.0094,
        135.6668,
      ),
      makePlace(
        "osaka-dotonbori",
        "Osaka — Dotonbori",
        "Japan",
        34.6687,
        135.5013,
      ),
    ];
    const rig = new CameraRig();
    const globeObj = new THREE.Object3D();
    globeObj.rotation.copy(globeEulerForLatLon(34.9, 135.65));
    globeObj.updateMatrixWorld(true);
    rig.setGlobeTarget(34.9, 135.65, DEFAULT_GLOBE_DISTANCE);
    rig.applyGlobeInteractivePose();
    const [cluster] = computeScreenClusters(
      places,
      globeObj.matrixWorld,
      rig.camera,
      { width: 1280, height: 720 },
      56,
    );
    expect(cluster?.kind).toBe("cluster");
    const target = rig.computeClusterZoomTarget(cluster!);
    expect(target.distance).toBeGreaterThanOrEqual(MIN_GLOBE_DISTANCE);
    expect(target.distance).toBeLessThanOrEqual(1.42);
    expect(target.lat).toBeCloseTo(34.89, 1);
    expect(target.lon).toBeCloseTo(135.65, 1);
  });

  it("resets Level 3 free orbit camera to Home pose at origin looking down -Z", () => {
    const rig = new CameraRig();
    rig.setActivePhoto({ width: 1024, height: 768, focal_px: 920.5 });
    rig.orbitFullCloudBy(120, -40);
    rig.panFullCloudBy(20, 15);
    rig.zoomFullCloudBy(-2);
    rig.applyFullCloudInteractivePose();
    expect(rig.camera.position.length()).toBeGreaterThan(0.05);

    rig.resetToHome();
    rig.applyFullCloudInteractivePose();
    expect(rig.camera.position.x).toBeCloseTo(0, 5);
    expect(rig.camera.position.y).toBeCloseTo(0, 5);
    expect(rig.camera.position.z).toBeCloseTo(0, 5);

    const forward = new THREE.Vector3();
    rig.camera.getWorldDirection(forward);
    expect(forward.x).toBeCloseTo(0, 5);
    expect(forward.y).toBeCloseTo(0, 5);
    expect(forward.z).toBeCloseTo(-1, 5);
  });

  it("smoothly bridges camera position and FOV across collapse_to_container and interactive blends", () => {
    const rig = new CameraRig();
    const photo = { width: 1024, height: 768, focal_px: 920.5 };
    rig.setActivePhoto(photo);
    const photoFov = computePhotoFovYDeg(768, 920.5);

    rig.applyDeterministicPose(
      makeEvalState({
        level: "container",
        phase: "collapse_to_container",
        globeDistance: 1.95,
        collapseProgress: 0,
      }),
    );
    expect(rig.camera.position.z).toBeCloseTo(0, 5);
    expect(rig.camera.fov).toBeCloseTo(photoFov, 5);

    rig.applyDeterministicPose(
      makeEvalState({
        level: "container",
        phase: "collapse_to_container",
        globeDistance: 1.95,
        collapseProgress: 0.425,
      }),
    );
    expect(rig.camera.position.z).toBeGreaterThan(0);
    expect(rig.camera.position.z).toBeLessThan(1.95);
    expect(rig.camera.fov).toBeCloseTo((photoFov + 42) * 0.5, 4);

    rig.applyDeterministicPose(
      makeEvalState({
        level: "container",
        phase: "collapse_to_container",
        globeDistance: 1.95,
        collapseProgress: 0.85,
      }),
    );
    expect(rig.camera.position.z).toBeCloseTo(1.95, 5);
    expect(rig.camera.fov).toBeCloseTo(42, 5);

    rig.setGlobeTarget(35, 135, 2.2);
    rig.resetToHome();
    rig.applyBlendedInteractivePose(0);
    expect(rig.camera.position.z).toBeCloseTo(0, 5);
    expect(rig.camera.fov).toBeCloseTo(photoFov, 5);

    rig.applyBlendedInteractivePose(1);
    expect(rig.camera.position.z).toBeCloseTo(2.2, 5);
    expect(rig.camera.fov).toBeCloseTo(42, 5);
  });
});

describe("EarthLayer", () => {
  it("constructs points, wraps 4-slot ripples, respects frozen/dim/arcs/visible states", () => {
    const layer = new EarthLayer(makeTestDots(20));
    const places = [
      makePlace("a", "Place A", "Japan", 35.0, 135.7),
      makePlace("b", "Place B", "Europe", 48.8, 2.35),
    ];
    layer.setArcs(places, [{ from: "a", to: "b" }]);
    layer.setRotation(35.0, 135.7);

    const dotsPoints = layer.group.children.find(
      (child): child is THREE.Points => child instanceof THREE.Points,
    );
    const shellMesh = layer.group.children.find(
      (child): child is THREE.Mesh => child instanceof THREE.Mesh,
    );
    const arcsGroup = layer.group.children.find(
      (child): child is THREE.Group => child instanceof THREE.Group,
    );
    expect(dotsPoints).toBeDefined();
    expect(shellMesh).toBeDefined();
    expect(arcsGroup).toBeDefined();
    expect(arcsGroup?.children).toHaveLength(1);
    expect(arcsGroup?.visible).toBe(true);

    const dotsMat = dotsPoints!.material as THREE.ShaderMaterial;
    const shellMat = shellMesh!.material as THREE.ShaderMaterial;

    expect(layer.getGlobeMatrix()).toBeInstanceOf(THREE.Matrix4);

    // 5 ripples should overwrite slot 0 (4-slot ring buffer wraparound).
    for (let i = 0; i < 5; i++) {
      layer.triggerRipple(latLonToVec3(10 * i, 20 * i, 1), i * 0.5, 1.0 + i * 0.1);
    }
    const rippleStarts = dotsMat.uniforms.uRippleStart.value as number[];
    const rippleStrengths = dotsMat.uniforms.uRippleStrength.value as number[];
    const rippleOrigins = dotsMat.uniforms.uRippleOrigin
      .value as THREE.Vector3[];
    expect(rippleStarts).toEqual([2.0, 0.5, 1.0, 1.5]);
    expect(rippleStrengths).toEqual([1.4, 1.1, 1.2, 1.3]);
    const fifthOrigin = latLonToVec3(40, 80, 1);
    expect(rippleOrigins[0]?.x).toBeCloseTo(fifthOrigin.x, 5);
    expect(rippleOrigins[0]?.y).toBeCloseTo(fifthOrigin.y, 5);
    expect(rippleOrigins[0]?.z).toBeCloseTo(fifthOrigin.z, 5);
    const secondOrigin = latLonToVec3(10, 20, 1);
    expect(rippleOrigins[1]?.x).toBeCloseTo(secondOrigin.x, 5);
    expect(rippleOrigins[1]?.y).toBeCloseTo(secondOrigin.y, 5);
    expect(rippleOrigins[1]?.z).toBeCloseTo(secondOrigin.z, 5);

    // Advancing while unfrozen updates uTime; freezing holds uTime steady.
    layer.update(2.5);
    expect(dotsMat.uniforms.uTime.value).toBe(2.5);

    layer.setFrozen(true);
    expect(layer.isFrozen()).toBe(true);
    layer.update(10.0);
    expect(dotsMat.uniforms.uTime.value).toBe(2.5);

    layer.applyEvalState(
      makeEvalState({
        earthFrozen: true,
        timeSec: 99.0,
      }),
    );
    expect(dotsMat.uniforms.uTime.value).toBe(2.5);

    // Dim factor propagates to getter and both dot/shell uniforms, and clamps.
    layer.setDimFactor(0.65);
    expect(layer.getDimFactor()).toBeCloseTo(0.65, 6);
    expect(dotsMat.uniforms.uDimFactor.value).toBeCloseTo(0.65, 6);
    expect(shellMat.uniforms.uDimFactor.value).toBeCloseTo(0.65, 6);

    layer.setDimFactor(1.5);
    expect(layer.getDimFactor()).toBe(1);
    layer.setDimFactor(-0.2);
    expect(layer.getDimFactor()).toBe(0);

    layer.setVisible(false);
    expect(layer.group.visible).toBe(false);

    // Unfreezing via applyEvalState updates time, dim factor, visibility, and arcs.
    layer.applyEvalState(
      makeEvalState({
        earthVisible: true,
        earthFrozen: false,
        earthDimFactor: 0.2,
        showArcs: false,
        timeSec: 4.5,
      }),
    );
    expect(layer.group.visible).toBe(true);
    expect(layer.isFrozen()).toBe(false);
    expect(layer.getDimFactor()).toBeCloseTo(0.2, 6);
    expect(dotsMat.uniforms.uDimFactor.value).toBeCloseTo(0.2, 6);
    expect(shellMat.uniforms.uDimFactor.value).toBeCloseTo(0.2, 6);
    expect(dotsMat.uniforms.uTime.value).toBe(4.5);
    expect(arcsGroup?.visible).toBe(false);

    layer.dispose();
  });

  it("keeps EarthLayer GLSL ES shaders free of inverted smoothstep, unguarded pow, and uncapped point sizes", () => {
    const layer = new EarthLayer(makeTestDots(8));
    const dotsPoints = layer.group.children.find(
      (child): child is THREE.Points => child instanceof THREE.Points,
    )!;
    const shellMesh = layer.group.children.find(
      (child): child is THREE.Mesh => child instanceof THREE.Mesh,
    )!;
    const dotsMat = dotsPoints.material as THREE.ShaderMaterial;
    const shellMat = shellMesh.material as THREE.ShaderMaterial;

    const shaders: Array<[string, string]> = [
      ["EarthLayer dot vertex", dotsMat.vertexShader],
      ["EarthLayer dot fragment", dotsMat.fragmentShader],
      ["EarthLayer shell vertex", shellMat.vertexShader],
      ["EarthLayer shell fragment", shellMat.fragmentShader],
    ];
    const smoothstepRe = /smoothstep\(\s*(-?\d*\.?\d+)\s*,\s*(-?\d*\.?\d+)\s*,/g;
    for (const [label, glsl] of shaders) {
      for (const match of glsl.matchAll(smoothstepRe)) {
        const edge0 = Number.parseFloat(match[1]);
        const edge1 = Number.parseFloat(match[2]);
        expect(edge0, `${label}: inverted smoothstep(${edge0}, ${edge1}, ...)`).toBeLessThan(edge1);
      }
    }

    expect(shellMat.fragmentShader).not.toMatch(/\bpow\(\s*1\.0\s*-\s*ndotv\s*,/);
    expect(shellMat.fragmentShader).toMatch(/pow\(\s*max\(\s*1\.0\s*-\s*ndotv\s*,/);
    expect(dotsMat.vertexShader).toMatch(/gl_PointSize\s*=\s*min\(/);
    expect(dotsMat.vertexShader).toContain("24.0 * uPixelRatio");

    layer.dispose();
  });
});
