import * as THREE from "three";
import { computePhotoFovYDeg } from "../data/glp1";
import type { SceneEvalState } from "../types/state";
import type { ClusterMarker } from "./Clustering";
import {
  DEG2RAD,
  GLOBE_RADIUS,
  greatCircleAngle,
  latLonToVec3,
  normalizeLonDeg,
  vec3ToLatLon,
} from "./geo";

export { computePhotoFovYDeg } from "../data/glp1";

export const MIN_GLOBE_DISTANCE = 1.35;
export const MAX_GLOBE_DISTANCE = 2.85;
export const DEFAULT_GLOBE_DISTANCE = 2.75;
export const GLOBE_FOV_Y_DEG = 42;
export const HOME_DEPTH_M = 3.0;

const MAX_GLOBE_LAT_DEG = 82;
const MIN_FULL_RADIUS = 0.6;
const MAX_FULL_RADIUS = 12.0;
const FULL_PITCH_LIMIT_RAD = 1.35;
const INERTIA_DAMPING = 6.5;

function smoothstep01(edge0: number, edge1: number, x: number): number {
  const t = THREE.MathUtils.clamp(
    (x - edge0) / Math.max(edge1 - edge0, 1e-6),
    0,
    1,
  );
  return t * t * (3 - 2 * t);
}

export interface GlobePose {
  lat: number;
  lon: number;
  distance: number;
}

export interface PhotoIntrinsics {
  width: number;
  height: number;
  focal_px: number;
}

/**
 * Manages the shared Three.js PerspectiveCamera across all 3 levels:
 * - Level 1/2 globe drag, inertia, clamped scroll/pinch zoom, cluster targeting
 * - Level 3 Free 3D orbit/pan/zoom around (0, 0, -3.0) with Home reset
 * - Pure deterministic pose evaluation for Director Mode video export
 */
export class CameraRig {
  readonly camera: THREE.PerspectiveCamera;

  private viewportWidth = 1280;
  private viewportHeight = 720;

  private globeLatDeg = 35.0;
  private globeLonDeg = 135.7;
  private globeDistance = DEFAULT_GLOBE_DISTANCE;
  private velLatDeg = 0;
  private velLonDeg = 0;

  private activePhoto: PhotoIntrinsics | null = null;
  private orbitYawRad = 0;
  private orbitPitchRad = 0;
  private orbitRadius = HOME_DEPTH_M;
  private readonly orbitTarget = new THREE.Vector3(0, 0, -HOME_DEPTH_M);

  constructor(initialAspect = 16 / 9) {
    this.camera = new THREE.PerspectiveCamera(
      GLOBE_FOV_Y_DEG,
      initialAspect,
      0.05,
      50,
    );
    this.camera.position.set(0, 0, this.globeDistance);
    this.camera.lookAt(0, 0, 0);
  }

  get viewportAspect(): number {
    return this.viewportHeight > 0
      ? this.viewportWidth / this.viewportHeight
      : 16 / 9;
  }

  setViewport(width: number, height: number): void {
    this.viewportWidth = Math.max(1, width);
    this.viewportHeight = Math.max(1, height);
    this.camera.aspect = this.viewportAspect;
    this.camera.updateProjectionMatrix();
  }

  setActivePhoto(photo: PhotoIntrinsics | null): void {
    this.activePhoto = photo;
  }

  getGlobeState(): GlobePose {
    return {
      lat: this.globeLatDeg,
      lon: this.globeLonDeg,
      distance: this.globeDistance,
    };
  }

  setGlobeTarget(latDeg: number, lonDeg: number, distance: number): void {
    this.globeLatDeg = THREE.MathUtils.clamp(
      latDeg,
      -MAX_GLOBE_LAT_DEG,
      MAX_GLOBE_LAT_DEG,
    );
    this.globeLonDeg = normalizeLonDeg(lonDeg);
    this.globeDistance = THREE.MathUtils.clamp(
      distance,
      MIN_GLOBE_DISTANCE,
      MAX_GLOBE_DISTANCE,
    );
    this.velLatDeg = 0;
    this.velLonDeg = 0;
  }

  rotateGlobeBy(deltaScreenX: number, deltaScreenY: number): void {
    const scale = 0.16 * (this.globeDistance / DEFAULT_GLOBE_DISTANCE);
    const dLon = -deltaScreenX * scale;
    const dLat = deltaScreenY * scale;
    this.globeLonDeg = normalizeLonDeg(this.globeLonDeg + dLon);
    this.globeLatDeg = THREE.MathUtils.clamp(
      this.globeLatDeg + dLat,
      -MAX_GLOBE_LAT_DEG,
      MAX_GLOBE_LAT_DEG,
    );
    this.velLonDeg = dLon * 60;
    this.velLatDeg = dLat * 60;
  }

  zoomGlobeBy(delta: number): void {
    const next = this.globeDistance * Math.exp(delta * 0.0018);
    this.globeDistance = THREE.MathUtils.clamp(
      next,
      MIN_GLOBE_DISTANCE,
      MAX_GLOBE_DISTANCE,
    );
  }

  stepGlobeInertia(dtSec: number): boolean {
    if (dtSec <= 0) {
      return false;
    }
    const speed = Math.hypot(this.velLatDeg, this.velLonDeg);
    if (speed < 0.01) {
      this.velLatDeg = 0;
      this.velLonDeg = 0;
      return false;
    }
    this.globeLatDeg = THREE.MathUtils.clamp(
      this.globeLatDeg + this.velLatDeg * dtSec,
      -MAX_GLOBE_LAT_DEG,
      MAX_GLOBE_LAT_DEG,
    );
    this.globeLonDeg = normalizeLonDeg(
      this.globeLonDeg + this.velLonDeg * dtSec,
    );
    const decay = Math.exp(-INERTIA_DAMPING * dtSec);
    this.velLatDeg *= decay;
    this.velLonDeg *= decay;
    return true;
  }

  computeClusterZoomTarget(marker: ClusterMarker): GlobePose {
    const sum = new THREE.Vector3();
    for (const place of marker.places) {
      sum.add(latLonToVec3(place.lat, place.lon, GLOBE_RADIUS));
    }
    if (sum.lengthSq() === 0) {
      return {
        lat: this.globeLatDeg,
        lon: this.globeLonDeg,
        distance: MIN_GLOBE_DISTANCE + 0.03,
      };
    }
    const centroid = sum.normalize();
    const { lat, lon } = vec3ToLatLon(centroid);

    let maxAngle = 0;
    for (const place of marker.places) {
      const p = latLonToVec3(place.lat, place.lon, GLOBE_RADIUS);
      maxAngle = Math.max(maxAngle, greatCircleAngle(centroid, p));
    }

    const distance =
      maxAngle < 0.06
        ? MIN_GLOBE_DISTANCE + 0.03
        : THREE.MathUtils.clamp(
            1.15 + maxAngle * 1.85,
            MIN_GLOBE_DISTANCE + 0.03,
            2.2,
          );
    return { lat, lon, distance };
  }

  orbitFullCloudBy(deltaScreenX: number, deltaScreenY: number): void {
    this.orbitYawRad -= deltaScreenX * 0.006;
    this.orbitPitchRad = THREE.MathUtils.clamp(
      this.orbitPitchRad + deltaScreenY * 0.006,
      -FULL_PITCH_LIMIT_RAD,
      FULL_PITCH_LIMIT_RAD,
    );
  }

  panFullCloudBy(deltaScreenX: number, deltaScreenY: number): void {
    const panScale = this.orbitRadius * 0.0014;
    const right = new THREE.Vector3(1, 0, 0).applyQuaternion(
      this.camera.quaternion,
    );
    const up = new THREE.Vector3(0, 1, 0).applyQuaternion(
      this.camera.quaternion,
    );
    this.orbitTarget.addScaledVector(right, -deltaScreenX * panScale);
    this.orbitTarget.addScaledVector(up, deltaScreenY * panScale);
  }

  zoomFullCloudBy(delta: number): void {
    this.orbitRadius = THREE.MathUtils.clamp(
      this.orbitRadius * Math.exp(delta * 0.0012),
      MIN_FULL_RADIUS,
      MAX_FULL_RADIUS,
    );
  }

  resetToHome(): void {
    this.orbitYawRad = 0;
    this.orbitPitchRad = 0;
    this.orbitRadius = HOME_DEPTH_M;
    this.orbitTarget.set(0, 0, -HOME_DEPTH_M);
  }

  applyGlobeInteractivePose(): void {
    this.configureGlobeCamera(this.globeDistance);
  }

  applyFullCloudInteractivePose(): void {
    this.configureFullCamera(
      this.orbitYawRad,
      this.orbitPitchRad,
      this.orbitRadius,
      this.orbitTarget,
    );
  }

  applyBlendedInteractivePose(collapseProgress: number): void {
    const globeWeight = smoothstep01(0, 0.85, collapseProgress);
    this.configureBlendedPose(
      this.orbitYawRad,
      this.orbitPitchRad,
      this.orbitRadius,
      this.orbitTarget,
      this.globeDistance,
      globeWeight,
    );
  }

  applyDeterministicPose(state: SceneEvalState): void {
    if (state.level === "full") {
      const target = new THREE.Vector3(0, 0, -HOME_DEPTH_M);
      this.configureFullCamera(
        state.cameraArcDeg * DEG2RAD,
        0,
        HOME_DEPTH_M,
        target,
      );
      return;
    }

    const dist = THREE.MathUtils.clamp(
      state.globeDistance,
      MIN_GLOBE_DISTANCE,
      MAX_GLOBE_DISTANCE,
    );

    if (state.phase === "collapse_to_container") {
      const globeWeight = smoothstep01(0, 0.85, state.collapseProgress);
      this.configureBlendedPose(
        state.cameraArcDeg * DEG2RAD,
        0,
        HOME_DEPTH_M,
        new THREE.Vector3(0, 0, -HOME_DEPTH_M),
        dist,
        globeWeight,
      );
      return;
    }

    this.configureGlobeCamera(dist);
  }

  private configureBlendedPose(
    yawRad: number,
    pitchRad: number,
    radius: number,
    target: THREE.Vector3,
    globeDistance: number,
    globeWeight: number,
  ): void {
    const w = THREE.MathUtils.clamp(globeWeight, 0, 1);
    if (w <= 1e-6) {
      this.configureFullCamera(yawRad, pitchRad, radius, target);
      return;
    }
    if (w >= 1 - 1e-6) {
      this.configureGlobeCamera(globeDistance);
      return;
    }

    this.configureFullCamera(yawRad, pitchRad, radius, target);
    const fullPos = this.camera.position.clone();
    const fullQuat = this.camera.quaternion.clone();
    const fullFov = this.camera.fov;
    const fullFar = this.camera.far;

    const globePos = new THREE.Vector3(0, 0, globeDistance);
    const globeQuat = new THREE.Quaternion();

    this.camera.position.lerpVectors(fullPos, globePos, w);
    this.camera.quaternion.copy(fullQuat).slerp(globeQuat, w);
    this.camera.fov = THREE.MathUtils.lerp(fullFov, GLOBE_FOV_Y_DEG, w);
    this.camera.aspect = this.viewportAspect;
    this.camera.near = 0.05;
    this.camera.far = THREE.MathUtils.lerp(fullFar, 50, w);
    this.camera.updateProjectionMatrix();
    this.camera.updateMatrixWorld(true);
  }

  private configureGlobeCamera(distance: number): void {
    this.camera.fov = GLOBE_FOV_Y_DEG;
    this.camera.aspect = this.viewportAspect;
    this.camera.near = 0.05;
    this.camera.far = 50;
    this.camera.position.set(0, 0, distance);
    this.camera.up.set(0, 1, 0);
    this.camera.lookAt(0, 0, 0);
    this.camera.updateProjectionMatrix();
    this.camera.updateMatrixWorld(true);
  }

  private configureFullCamera(
    yawRad: number,
    pitchRad: number,
    radius: number,
    target: THREE.Vector3,
  ): void {
    const fovY = this.activePhoto
      ? computePhotoFovYDeg(this.activePhoto.height, this.activePhoto.focal_px)
      : 45;
    this.camera.fov = fovY;
    this.camera.aspect = this.viewportAspect;
    this.camera.near = 0.05;
    this.camera.far = 100;

    const cosPitch = Math.cos(pitchRad);
    const offsetX = radius * cosPitch * Math.sin(yawRad);
    const offsetY = radius * Math.sin(pitchRad);
    const offsetZ = radius * cosPitch * Math.cos(yawRad);

    this.camera.position.set(
      target.x + offsetX,
      target.y + offsetY,
      target.z + offsetZ,
    );
    this.camera.up.set(0, 1, 0);
    this.camera.lookAt(target);
    this.camera.updateProjectionMatrix();
    this.camera.updateMatrixWorld(true);
  }
}
