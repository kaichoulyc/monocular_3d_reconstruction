import * as THREE from "three";
import type { PlaceEntry } from "../types/manifest";
import { GLOBE_RADIUS, latLonToVec3 } from "./geo";

export interface ViewportSize {
  width: number;
  height: number;
}

export interface ClusterMarker {
  id: string;
  kind: "place" | "cluster";
  label: string;
  region: string;
  count: number;
  screenX: number;
  screenY: number;
  opacity: number;
  places: PlaceEntry[];
  anchor: THREE.Vector3;
}

interface ProjectedPlace {
  place: PlaceEntry;
  anchor: THREE.Vector3;
  worldPos: THREE.Vector3;
  screenX: number;
  screenY: number;
  facing: number;
  opacity: number;
}

const UNCLUSTER_DISTANCE = 1.42;
const FULL_CLUSTER_DISTANCE = 1.85;
const LIMB_FULL_FACING = 0.25;

function pickMajorityRegion(places: PlaceEntry[]): string {
  const counts = new Map<string, { label: string; count: number }>();
  for (const place of places) {
    const key = place.region.trim().toLowerCase();
    const existing = counts.get(key);
    if (existing) {
      existing.count += 1;
    } else {
      counts.set(key, { label: place.region, count: 1 });
    }
  }
  let best = places[0]?.region ?? "";
  let bestCount = -1;
  for (const entry of counts.values()) {
    if (entry.count > bestCount) {
      best = entry.label;
      bestCount = entry.count;
    }
  }
  return best;
}

function effectiveClusterRadius(
  baseRadiusPx: number,
  cameraDistance: number,
): number {
  const zoomFactor = THREE.MathUtils.clamp(
    (cameraDistance - UNCLUSTER_DISTANCE) /
      (FULL_CLUSTER_DISTANCE - UNCLUSTER_DISTANCE),
    0,
    1,
  );
  return baseRadiusPx * zoomFactor;
}

function projectVisiblePlaces(
  places: PlaceEntry[],
  globeMatrix: THREE.Matrix4,
  camera: THREE.Camera,
  viewport: ViewportSize,
): ProjectedPlace[] {
  const center = new THREE.Vector3().setFromMatrixPosition(globeMatrix);
  const worldNormal = new THREE.Vector3();
  const toCam = new THREE.Vector3();
  const projected: ProjectedPlace[] = [];

  for (const place of places) {
    const anchor = latLonToVec3(place.lat, place.lon, GLOBE_RADIUS);
    const worldPos = anchor.clone().applyMatrix4(globeMatrix);
    worldNormal.copy(worldPos).sub(center).normalize();
    toCam.copy(camera.position).sub(worldPos).normalize();
    const facing = worldNormal.dot(toCam);
    if (facing <= 0) {
      continue;
    }

    const ndc = worldPos.clone().project(camera);
    if (ndc.z < -1 || ndc.z > 1) {
      continue;
    }

    const screenX = (ndc.x * 0.5 + 0.5) * viewport.width;
    const screenY = (-ndc.y * 0.5 + 0.5) * viewport.height;
    const opacity = THREE.MathUtils.smoothstep(facing, 0, LIMB_FULL_FACING);
    projected.push({
      place,
      anchor,
      worldPos,
      screenX,
      screenY,
      facing,
      opacity,
    });
  }

  // Sort deterministically by place id so cluster composition is stable.
  projected.sort((a, b) => a.place.id.localeCompare(b.place.id));
  return projected;
}

function buildClusterMarker(
  group: ProjectedPlace[],
  globeMatrix: THREE.Matrix4,
  camera: THREE.Camera,
  viewport: ViewportSize,
): ClusterMarker {
  if (group.length === 1) {
    const item = group[0];
    return {
      id: item.place.id,
      kind: "place",
      label: item.place.name,
      region: item.place.region,
      count: 1,
      screenX: item.screenX,
      screenY: item.screenY,
      opacity: item.opacity,
      places: [item.place],
      anchor: item.anchor.clone(),
    };
  }

  const avgAnchor = new THREE.Vector3();
  let maxOpacity = 0;
  for (const item of group) {
    avgAnchor.add(item.anchor);
    if (item.opacity > maxOpacity) {
      maxOpacity = item.opacity;
    }
  }
  if (avgAnchor.lengthSq() > 0) {
    avgAnchor.normalize().multiplyScalar(GLOBE_RADIUS);
  } else {
    avgAnchor.copy(group[0].anchor);
  }

  const worldAnchor = avgAnchor.clone().applyMatrix4(globeMatrix);
  const ndc = worldAnchor.project(camera);
  const screenX = (ndc.x * 0.5 + 0.5) * viewport.width;
  const screenY = (-ndc.y * 0.5 + 0.5) * viewport.height;
  const places = group.map((g) => g.place);
  const region = pickMajorityRegion(places);
  const id = `cluster:${places.map((p) => p.id).join("+")}`;

  return {
    id,
    kind: "cluster",
    label: `${region.toUpperCase()} · ${places.length}`,
    region,
    count: places.length,
    screenX,
    screenY,
    opacity: maxOpacity,
    places,
    anchor: avgAnchor,
  };
}

/**
 * Projects front-hemisphere places into screen space and greedily clusters
 * markers within `clusterRadiusPx` (smoothly relaxing to 0 near max zoom so
 * tight regional spots always separate cleanly when zoomed in).
 */
export function computeScreenClusters(
  places: PlaceEntry[],
  globeMatrix: THREE.Matrix4,
  camera: THREE.Camera,
  viewport: ViewportSize,
  clusterRadiusPx = 56,
): ClusterMarker[] {
  if (places.length === 0 || viewport.width <= 0 || viewport.height <= 0) {
    return [];
  }

  camera.updateMatrixWorld();
  const sphereCenter = new THREE.Vector3().setFromMatrixPosition(globeMatrix);
  const cameraDistance = camera.position.distanceTo(sphereCenter);
  const radius = effectiveClusterRadius(clusterRadiusPx, cameraDistance);
  const radiusSq = radius * radius;

  const visible = projectVisiblePlaces(places, globeMatrix, camera, viewport);
  const assigned = new Uint8Array(visible.length);
  const markers: ClusterMarker[] = [];

  for (let i = 0; i < visible.length; i++) {
    if (assigned[i] === 1) {
      continue;
    }
    const seed = visible[i];
    assigned[i] = 1;
    const group: ProjectedPlace[] = [seed];

    if (radius > 0) {
      for (let j = i + 1; j < visible.length; j++) {
        if (assigned[j] === 1) {
          continue;
        }
        const cand = visible[j];
        const dx = cand.screenX - seed.screenX;
        const dy = cand.screenY - seed.screenY;
        if (dx * dx + dy * dy <= radiusSq) {
          assigned[j] = 1;
          group.push(cand);
        }
      }
    }

    markers.push(buildClusterMarker(group, globeMatrix, camera, viewport));
  }

  return markers;
}
