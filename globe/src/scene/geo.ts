import * as THREE from "three";

export const DEG2RAD = Math.PI / 180;
export const RAD2DEG = 180 / Math.PI;
export const GLOBE_RADIUS = 1.0;

export interface LatLon {
  lat: number;
  lon: number;
}

/**
 * Normalizes a longitude angle in degrees into [-180, 180].
 */
export function normalizeLonDeg(lonDeg: number): number {
  let lon = ((lonDeg + 180) % 360 + 360) % 360 - 180;
  if (lon === -180 && lonDeg > 0) {
    lon = 180;
  }
  return Object.is(lon, -0) ? 0 : lon;
}

/**
 * Converts geographic (latDeg, lonDeg) to Three.js Y-up Cartesian coordinates
 * matching the Earth landmass dot cloud convention.
 */
export function latLonToVec3(
  latDeg: number,
  lonDeg: number,
  radius = GLOBE_RADIUS,
): THREE.Vector3 {
  const phi = (90 - latDeg) * DEG2RAD;
  const theta = (lonDeg + 180) * DEG2RAD;
  const sinPhi = Math.sin(phi);
  return new THREE.Vector3(
    -radius * sinPhi * Math.cos(theta),
    radius * Math.cos(phi),
    radius * sinPhi * Math.sin(theta),
  );
}

/**
 * Converts a Three.js Y-up Cartesian vector back to geographic degrees.
 */
export function vec3ToLatLon(v: THREE.Vector3): LatLon {
  const len = v.length();
  if (len === 0) {
    return { lat: 0, lon: 0 };
  }
  const ny = THREE.MathUtils.clamp(v.y / len, -1, 1);
  const phi = Math.acos(ny);
  const lat = 90 - phi * RAD2DEG;
  const sinPhi = Math.sin(phi);
  if (sinPhi < 1e-7) {
    return { lat, lon: 0 };
  }
  const nx = v.x / len;
  const nz = v.z / len;
  const lon = normalizeLonDeg(Math.atan2(nz, -nx) * RAD2DEG - 180);
  return { lat, lon };
}

/**
 * Returns the Three.js XYZ Euler rotation that rotates the globe so that
 * (latDeg, lonDeg) faces straight along +Z toward the default globe camera.
 */
export function globeEulerForLatLon(
  latDeg: number,
  lonDeg: number,
): THREE.Euler {
  return new THREE.Euler(latDeg * DEG2RAD, -(lonDeg + 90) * DEG2RAD, 0, "XYZ");
}

/**
 * Computes the great-circle angle (in radians) between two unit vectors.
 */
export function greatCircleAngle(a: THREE.Vector3, b: THREE.Vector3): number {
  const dot = THREE.MathUtils.clamp(a.dot(b), -1, 1);
  return Math.acos(dot);
}
