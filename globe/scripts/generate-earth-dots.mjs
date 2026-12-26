import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { feature } from "topojson-client";

const require = createRequire(import.meta.url);
const __dirname = dirname(fileURLToPath(import.meta.url));
const OUT_PATH = resolve(__dirname, "../public/data/earth_dots.bin");

const TARGET_COUNT = 35_000;
const EDOT_HEADER_BYTES = 16;
const EDOT_VERSION = 1;
const DEG2RAD = Math.PI / 180;
const RAD2DEG = 180 / Math.PI;
const GOLDEN_ANGLE = Math.PI * (3 - Math.sqrt(5));

function mulberry32(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function wrapDeltaLon(dLon) {
  if (dLon > 180) return dLon - 360;
  if (dLon < -180) return dLon + 360;
  return dLon;
}

function prepareRing(rawCoords) {
  const n = rawCoords.length;
  let minLat = 90;
  let maxLat = -90;
  let minLon = rawCoords[0][0];
  let maxLon = rawCoords[0][0];
  let deltaLonSum = 0;

  const unwrapped = new Array(n);
  unwrapped[0] = [rawCoords[0][0], rawCoords[0][1]];

  for (let i = 0; i < n; i++) {
    const [lon, lat] = rawCoords[i];
    if (lat < minLat) minLat = lat;
    if (lat > maxLat) maxLat = lat;
    if (i > 0) {
      const dLon = wrapDeltaLon(lon - rawCoords[i - 1][0]);
      deltaLonSum += dLon;
      const uLon = unwrapped[i - 1][0] + dLon;
      unwrapped[i] = [uLon, lat];
      if (uLon < minLon) minLon = uLon;
      if (uLon > maxLon) maxLon = uLon;
    }
  }

  // Natural Earth 110m Antarctica encloses the South Pole (wrapped delta ≈ ±360).
  const enclosesPole = Math.abs(deltaLonSum) > 180;
  const southPole = enclosesPole && maxLat < 0;
  return {
    coords: southPole ? rawCoords : unwrapped,
    minLat: southPole ? -90 : minLat,
    maxLat,
    minLon: southPole ? -180 : minLon,
    maxLon: southPole ? 180 : maxLon,
    southPole,
  };
}

function pointInPolarRing(lon, lat, coords) {
  // Cast a meridian ray south from (lon, lat) toward the South Pole.
  // Because the polygon encloses the South Pole, even crossings => inside.
  let crossings = 0;
  const count = coords.length;
  for (let i = 0, j = count - 1; i < count; j = i++) {
    const dI = wrapDeltaLon(coords[i][0] - lon);
    const dJ = wrapDeltaLon(coords[j][0] - lon);
    if ((dI > 0) === (dJ > 0)) continue;
    const span = dI - dJ;
    if (Math.abs(span) >= 180) continue;
    const t = -dJ / span;
    const intersectLat = coords[j][1] + t * (coords[i][1] - coords[j][1]);
    if (intersectLat < lat) {
      crossings += 1;
    }
  }
  return crossings % 2 === 0;
}

function pointInRing(lon, lat, ring) {
  if (lat < ring.minLat || lat > ring.maxLat) return false;

  if (ring.southPole) {
    return pointInPolarRing(lon, lat, ring.coords);
  }

  // Align test longitude to the ring's unwrapped longitude window.
  let testLon = lon;
  if (testLon < ring.minLon) testLon += 360;
  else if (testLon > ring.maxLon) testLon -= 360;
  if (testLon < ring.minLon || testLon > ring.maxLon) return false;

  const coords = ring.coords;
  let inside = false;
  const count = coords.length;

  for (let i = 0, j = count - 1; i < count; j = i++) {
    const lonI = coords[i][0];
    const latI = coords[i][1];
    const lonJ = coords[j][0];
    const latJ = coords[j][1];

    const crossesLat = (latI > lat) !== (latJ > lat);
    if (!crossesLat) continue;

    const t = (lat - latJ) / (latI - latJ);
    const intersectLon = lonJ + t * (lonI - lonJ);
    if (testLon < intersectLon) {
      inside = !inside;
    }
  }

  return inside;
}

function loadLandPolygons() {
  const atlasPath = require.resolve("world-atlas/land-110m.json");
  const topology = JSON.parse(readFileSync(atlasPath, "utf8"));
  const land = feature(topology, topology.objects.land);
  const features =
    land.type === "FeatureCollection" ? land.features : [land];

  const polygons = [];
  for (const feat of features) {
    const geom = feat.geometry;
    if (!geom) continue;
    if (geom.type === "Polygon") {
      polygons.push(geom.coordinates.map(prepareRing));
    } else if (geom.type === "MultiPolygon") {
      for (const polyCoords of geom.coordinates) {
        polygons.push(polyCoords.map(prepareRing));
      }
    }
  }
  return polygons;
}

function isLand(lon, lat, polygons) {
  // Handle extreme South Pole where planar rings collapse.
  if (lat <= -85.2) return true;
  for (let p = 0; p < polygons.length; p++) {
    const rings = polygons[p];
    if (!pointInRing(lon, lat, rings[0])) continue;
    let inHole = false;
    for (let h = 1; h < rings.length; h++) {
      if (pointInRing(lon, lat, rings[h])) {
        inHole = true;
        break;
      }
    }
    if (!inHole) return true;
  }
  return false;
}

function latLonToUnitSphere(latDeg, lonDeg) {
  const phi = (90 - latDeg) * DEG2RAD;
  const theta = (lonDeg + 180) * DEG2RAD;
  const sinPhi = Math.sin(phi);
  return [
    -sinPhi * Math.cos(theta),
    Math.cos(phi),
    sinPhi * Math.sin(theta),
  ];
}

function sampleLandDots(polygons, targetCount) {
  // ~29% of Earth's surface is land; scan a Fibonacci lattice sized to hit targetCount evenly.
  const latticeCount = 122_000;
  const rng = mulberry32(0x45444f54);
  const candidates = [];
  const spacingRad = Math.sqrt((4 * Math.PI) / latticeCount);
  const jitterScale = spacingRad * 0.35;

  for (let i = 0; i < latticeCount; i++) {
    const t = (i + 0.5) / latticeCount;
    const baseY = 1 - 2 * t;
    const r = Math.sqrt(Math.max(0, 1 - baseY * baseY));
    const phi = GOLDEN_ANGLE * i;
    let x = Math.cos(phi) * r;
    let y = baseY;
    let z = Math.sin(phi) * r;

    // Slight isotropic tangent jitter so dots read organically without grid moiré.
    x += (rng() - 0.5) * 2 * jitterScale;
    y += (rng() - 0.5) * 2 * jitterScale;
    z += (rng() - 0.5) * 2 * jitterScale;
    const invLen = 1 / Math.hypot(x, y, z);
    x *= invLen;
    y *= invLen;
    z *= invLen;

    const latDeg = Math.asin(Math.max(-1, Math.min(1, y))) * RAD2DEG;
    const lonDeg = Math.atan2(z, -x) * RAD2DEG - 180;
    const normLon = ((lonDeg + 540) % 360) - 180;

    if (isLand(normLon, latDeg, polygons)) {
      candidates.push(latLonToUnitSphere(latDeg, normLon));
    }
  }

  if (candidates.length < targetCount) {
    throw new Error(
      `Insufficient land dots sampled: got ${candidates.length}, need ${targetCount}.`,
    );
  }

  // Uniform deterministic thinning if slightly over targetCount.
  const selected = [];
  for (let i = 0; i < targetCount; i++) {
    const idx = Math.floor((i * candidates.length) / targetCount);
    selected.push(candidates[idx]);
  }
  return { selected, rawCount: candidates.length };
}

function writeEdot(points, outPath) {
  const count = points.length;
  const buf = new ArrayBuffer(EDOT_HEADER_BYTES + count * 12);
  const view = new DataView(buf);

  view.setUint8(0, 0x45); // 'E'
  view.setUint8(1, 0x44); // 'D'
  view.setUint8(2, 0x4f); // 'O'
  view.setUint8(3, 0x54); // 'T'
  view.setUint32(4, EDOT_VERSION, true);
  view.setUint32(8, count, true);
  view.setUint32(12, 0, true);

  let offset = EDOT_HEADER_BYTES;
  for (let i = 0; i < count; i++) {
    const [x, y, z] = points[i];
    view.setFloat32(offset, x, true);
    view.setFloat32(offset + 4, y, true);
    view.setFloat32(offset + 8, z, true);
    offset += 12;
  }

  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, Buffer.from(buf));
  return buf.byteLength;
}

function verifyKeyLocations(polygons) {
  const checks = [
    ["Kyoto", 135.78, 35.0, true],
    ["Chicago", -87.6, 41.8, true],
    ["London", -0.12, 51.5, true],
    ["Sydney", 151.2, -33.86, true],
    ["Cairo", 31.23, 30.04, true],
    ["Rio", -43.17, -22.9, true],
    ["Antarctica", 0.0, -82.0, true],
    ["Southern Ocean", 0.0, -64.0, false],
    ["Central Pacific", -150.0, 0.0, false],
    ["Mid Atlantic", -40.0, 25.0, false],
    ["Indian Ocean", 75.0, -25.0, false],
  ];
  for (const [name, lon, lat, expected] of checks) {
    const actual = isLand(lon, lat, polygons);
    if (actual !== expected) {
      throw new Error(
        `Land check failed for ${name} (${lat}, ${lon}): expected ${expected}, got ${actual}.`,
      );
    }
  }
}

const polygons = loadLandPolygons();
verifyKeyLocations(polygons);
const { selected, rawCount } = sampleLandDots(polygons, TARGET_COUNT);
const bytes = writeEdot(selected, OUT_PATH);
console.log(
  `Generated ${selected.length} dots (from ${rawCount} land hits across ${polygons.length} polygons) -> ${OUT_PATH} (${bytes} bytes)`,
);
