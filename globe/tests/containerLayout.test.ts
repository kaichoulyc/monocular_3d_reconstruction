import * as THREE from "three";
import { describe, expect, it } from "vitest";
import { computePhotoFovYDeg, type Glp1Data } from "../src/data/glp1";
import {
  computeAdaptiveGrid,
  computeContainerFrameRect,
  ContainerLayer,
  type GridSlot,
} from "../src/scene/ContainerLayer";
import { FullCloudLayer } from "../src/scene/FullCloudLayer";

function makeSyntheticCloud(
  pointCount: number,
  seedOffset = 0,
  width = 1280,
  height = 960,
  focalPx = 1000,
): Glp1Data {
  const positions = new Float32Array(pointCount * 3);
  const colors = new Float32Array(pointCount * 3);
  const edgeWeights = new Float32Array(pointCount);
  const seeds = new Float32Array(pointCount);

  for (let i = 0; i < pointCount; i++) {
    const t = pointCount > 1 ? i / (pointCount - 1) : 0.5;
    positions[i * 3] = (t - 0.5) * 2.0;
    positions[i * 3 + 1] = Math.sin(t * Math.PI * 2 + seedOffset) * 0.7;
    positions[i * 3 + 2] = -3.0 + (t - 0.5) * 0.8;

    colors[i * 3] = 0.2 + 0.6 * t;
    colors[i * 3 + 1] = 0.8;
    colors[i * 3 + 2] = 0.65;

    edgeWeights[i] = t;
    seeds[i] = (t + seedOffset * 0.13) % 1.0;
  }

  return {
    header: {
      version: 1,
      pointCount,
      width,
      height,
      focalPx,
      centerDepthM: 3.0,
      boundsMin: [-1, -0.7, -3.4],
      boundsScale: [2, 1.4, 0.8],
      flags: 0,
    },
    positions,
    colors,
    edgeWeights,
    seeds,
  };
}

function slotsOverlap(a: GridSlot, b: GridSlot): boolean {
  const eps = 1e-6;
  const aLeft = a.ndcX - a.widthNdc * 0.5;
  const aRight = a.ndcX + a.widthNdc * 0.5;
  const aBottom = a.ndcY - a.heightNdc * 0.5;
  const aTop = a.ndcY + a.heightNdc * 0.5;

  const bLeft = b.ndcX - b.widthNdc * 0.5;
  const bRight = b.ndcX + b.widthNdc * 0.5;
  const bBottom = b.ndcY - b.heightNdc * 0.5;
  const bTop = b.ndcY + b.heightNdc * 0.5;

  const overlapX = Math.min(aRight, bRight) - Math.max(aLeft, bLeft);
  const overlapY = Math.min(aTop, bTop) - Math.max(aBottom, bBottom);
  return overlapX > eps && overlapY > eps;
}

function assertValidCenteredGrid(slots: GridSlot[], expectedCount: number): void {
  expect(slots).toHaveLength(expectedCount);

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;

  const rows = new Map<number, GridSlot[]>();

  for (let i = 0; i < slots.length; i++) {
    const slot = slots[i];
    expect(slot.index).toBe(i);
    expect(slot.widthNdc).toBeGreaterThan(0);
    expect(slot.heightNdc).toBeGreaterThan(0);

    const left = slot.ndcX - slot.widthNdc * 0.5;
    const right = slot.ndcX + slot.widthNdc * 0.5;
    const bottom = slot.ndcY - slot.heightNdc * 0.5;
    const top = slot.ndcY + slot.heightNdc * 0.5;

    expect(left).toBeGreaterThanOrEqual(-0.85 - 1e-6);
    expect(right).toBeLessThanOrEqual(0.85 + 1e-6);
    expect(bottom).toBeGreaterThanOrEqual(-0.85 - 1e-6);
    expect(top).toBeLessThanOrEqual(0.85 + 1e-6);

    minX = Math.min(minX, left);
    maxX = Math.max(maxX, right);
    minY = Math.min(minY, bottom);
    maxY = Math.max(maxY, top);

    const rowList = rows.get(slot.row) ?? [];
    rowList.push(slot);
    rows.set(slot.row, rowList);
  }

  for (let i = 0; i < slots.length; i++) {
    for (let j = i + 1; j < slots.length; j++) {
      expect(slotsOverlap(slots[i], slots[j])).toBe(false);
    }
  }

  // Overall bounds are centered vertically and horizontally around 0.
  expect((minX + maxX) * 0.5).toBeCloseTo(0, 5);
  expect((minY + maxY) * 0.5).toBeCloseTo(0, 5);

  // Every individual row (including partial last row) is horizontally centered.
  for (const rowSlots of rows.values()) {
    const rowMinX = Math.min(...rowSlots.map((s) => s.ndcX - s.widthNdc * 0.5));
    const rowMaxX = Math.max(...rowSlots.map((s) => s.ndcX + s.widthNdc * 0.5));
    expect((rowMinX + rowMaxX) * 0.5).toBeCloseTo(0, 5);
  }
}

describe("computeAdaptiveGrid", () => {
  const counts = [1, 4, 7, 10, 12];
  const viewports = [
    { label: "desktop 16:9", aspect: 16 / 9 },
    { label: "mobile portrait 9:16", aspect: 9 / 16 },
    { label: "narrow square 1:1", aspect: 1.0 },
  ];

  for (const vp of viewports) {
    for (const count of counts) {
      it(`produces non-overlapping centered NDC slots inside [-0.85, 0.85] for ${count} photos on ${vp.label}`, () => {
        const slots = computeAdaptiveGrid(count, vp.aspect);
        assertValidCenteredGrid(slots, count);
      });
    }
  }

  it("uses expected adaptive column counts for 10..12, 5..9, and 1..4", () => {
    // 12 photos: 4x3 desktop, 3x4 narrow, 2x6 portrait
    const d12 = computeAdaptiveGrid(12, 16 / 9);
    expect(new Set(d12.map((s) => s.row)).size).toBe(3);
    expect(new Set(d12.map((s) => s.col)).size).toBe(4);

    const s12 = computeAdaptiveGrid(12, 1.0);
    expect(new Set(s12.map((s) => s.row)).size).toBe(4);
    expect(new Set(s12.map((s) => s.col)).size).toBe(3);

    const p12 = computeAdaptiveGrid(12, 9 / 16);
    expect(new Set(p12.map((s) => s.row)).size).toBe(6);
    expect(new Set(p12.map((s) => s.col)).size).toBe(2);

    // 7 photos on desktop: 3 cols, centered single item on row 2
    const d7 = computeAdaptiveGrid(7, 16 / 9);
    expect(new Set(d7.map((s) => s.row)).size).toBe(3);
    expect(d7[6].row).toBe(2);
    expect(d7[6].ndcX).toBeCloseTo(0, 5);

    // 1 photo: centered at origin
    const one = computeAdaptiveGrid(1, 16 / 9);
    expect(one[0].ndcX).toBeCloseTo(0, 5);
    expect(one[0].ndcY).toBeCloseTo(0, 5);
  });

  it("orders slots deterministically top-to-bottom, left-to-right", () => {
    const slots = computeAdaptiveGrid(10, 16 / 9);
    for (let i = 1; i < slots.length; i++) {
      const prev = slots[i - 1];
      const curr = slots[i];
      if (curr.row === prev.row) {
        expect(curr.ndcX).toBeGreaterThan(prev.ndcX);
        expect(curr.ndcY).toBeCloseTo(prev.ndcY, 5);
      } else {
        expect(curr.row).toBeGreaterThan(prev.row);
        expect(curr.ndcY).toBeLessThan(prev.ndcY);
      }
    }
  });
});

describe("ContainerLayer", () => {
  it("merges 1..12 mini clouds into one BufferGeometry with required attributes", () => {
    const layer = new ContainerLayer();
    const clouds = [
      makeSyntheticCloud(10, 0),
      makeSyntheticCloud(15, 1),
      makeSyntheticCloud(20, 2),
    ];
    const targetPin = new THREE.Vector3(0, 0.5, 0.866);

    layer.loadPlaceClouds(clouds, targetPin);

    const points = layer.getObject();
    const geom = points.geometry;
    expect(geom.getAttribute("aLocalPos").count).toBe(45);
    expect(geom.getAttribute("aColor").count).toBe(45);
    expect(geom.getAttribute("aEdge").count).toBe(45);
    expect(geom.getAttribute("aSeed").count).toBe(45);
    expect(geom.getAttribute("aPhotoIndex").count).toBe(45);
    expect(geom.getAttribute("aCellIndex").count).toBe(45);

    const photoIdx = geom.getAttribute("aPhotoIndex");
    expect(photoIdx.getX(0)).toBe(0);
    expect(photoIdx.getX(9)).toBe(0);
    expect(photoIdx.getX(10)).toBe(1);
    expect(photoIdx.getX(24)).toBe(1);
    expect(photoIdx.getX(25)).toBe(2);
    expect(photoIdx.getX(44)).toBe(2);

    layer.dispose();
  });

  it("rejects empty or >12 cloud sets", () => {
    const layer = new ContainerLayer();
    const pin = new THREE.Vector3(0, 0, 1);

    expect(() => layer.loadPlaceClouds([], pin)).toThrow();
    const tooMany = Array.from({ length: 13 }, (_, i) =>
      makeSyntheticCloud(4, i),
    );
    expect(() => layer.loadPlaceClouds(tooMany, pin)).toThrow();
    layer.dispose();
  });

  it("projects slot world centers back to exact GridSlot NDC coordinates", () => {
    const layer = new ContainerLayer();
    const clouds = Array.from({ length: 6 }, (_, i) =>
      makeSyntheticCloud(8, i),
    );
    const pin = new THREE.Vector3(0, 0, 1);
    layer.loadPlaceClouds(clouds, pin);

    const camera = new THREE.PerspectiveCamera(45, 16 / 9, 0.05, 50);
    camera.position.set(1.2, 0.8, 2.2);
    camera.lookAt(0, 0, 0);
    camera.updateMatrixWorld(true);
    camera.updateProjectionMatrix();

    const slots = computeAdaptiveGrid(6, 16 / 9);
    layer.setGridLayout(slots, camera);
    layer.setHoverIndex(2, 0.4, -0.3);
    layer.updateUniforms({
      timeSec: 1.5,
      openProgress: 1.0,
      mergeProgress: 0.0,
      dimOthersIndex: -1,
      dimOthersAmount: 0.0,
      targetPinWorld: pin,
      viewportHeight: 1080,
    });

    for (const slot of slots) {
      const worldCenter = layer.getSlotWorldCenter(slot.index);
      const projected = worldCenter.clone().project(camera);
      expect(projected.x).toBeCloseTo(slot.ndcX, 4);
      expect(projected.y).toBeCloseTo(slot.ndcY, 4);
      expect(layer.getSlotWorldScale(slot.index)).toBeGreaterThan(0);
    }

    layer.dispose();
  });

  it("computes aligned container frame rects and orders WebGL backdrop behind mini clouds", () => {
    const fallback = computeContainerFrameRect([]);
    expect(fallback.leftPct).toBe(8);
    expect(fallback.topPct).toBe(9);
    expect(fallback.widthPct).toBe(84);
    expect(fallback.heightPct).toBe(82);

    const slots = computeAdaptiveGrid(6, 16 / 9);
    const rect = computeContainerFrameRect(slots);
    expect(rect.leftPct).toBeGreaterThanOrEqual(2);
    expect(rect.topPct).toBeGreaterThanOrEqual(2.5);
    expect(rect.leftPct + rect.widthPct).toBeLessThanOrEqual(98.001);
    expect(rect.topPct + rect.heightPct).toBeLessThanOrEqual(97.501);
    expect(rect.ndcCenterX).toBeCloseTo(
      (rect.leftPct + rect.widthPct * 0.5 - 50) / 50,
      6,
    );
    expect(rect.ndcCenterY).toBeCloseTo(
      (50 - (rect.topPct + rect.heightPct * 0.5)) / 50,
      6,
    );

    const layer = new ContainerLayer();
    const backdrop = layer.getBackdropObject();
    const points = layer.getObject();
    expect(backdrop.renderOrder).toBeLessThan(points.renderOrder);
    expect(backdrop.visible).toBe(false);

    layer.setVisible(true);
    layer.updateUniforms({
      timeSec: 0,
      openProgress: 1,
      mergeProgress: 0,
      dimOthersIndex: -1,
      dimOthersAmount: 0,
      targetPinWorld: new THREE.Vector3(0, 0, 1),
      viewportHeight: 1080,
      backdropOpacity: 0.9,
    });
    expect(backdrop.visible).toBe(true);
    expect(points.visible).toBe(true);

    layer.updateUniforms({
      timeSec: 0,
      openProgress: 1,
      mergeProgress: 0,
      dimOthersIndex: -1,
      dimOthersAmount: 0,
      targetPinWorld: new THREE.Vector3(0, 0, 1),
      viewportHeight: 1080,
      backdropOpacity: 0,
    });
    expect(backdrop.visible).toBe(false);
    expect(points.visible).toBe(true);

    layer.dispose();
  });
});

describe("FullCloudLayer", () => {
  it("loads a cloud, preserves pinhole FOV, updates crossfade/collapse, and disposes cleanly", () => {
    const layer = new FullCloudLayer();
    const cloud = makeSyntheticCloud(32, 0, 1280, 960, 1000);

    layer.setCloud(cloud);
    expect(layer.getFovYDeg()).toBeCloseTo(computePhotoFovYDeg(960, 1000), 6);

    layer.setCrossfade(0.25, 0.75);
    layer.setVisible(true);
    layer.update(1.2, true, 1080, 0.5, new THREE.Vector3(0.2, 0.1, -1.0), 0.3);

    expect(layer.getObject().visible).toBe(true);
    layer.setVisible(false);
    expect(layer.getObject().visible).toBe(false);

    layer.dispose();
  });
});

function assertValidGlslSafety(label: string, glsl: string): void {
  const smoothstepRe = /smoothstep\(\s*(-?\d*\.?\d+)\s*,\s*(-?\d*\.?\d+)\s*,/g;
  for (const match of glsl.matchAll(smoothstepRe)) {
    const edge0 = Number.parseFloat(match[1]);
    const edge1 = Number.parseFloat(match[2]);
    expect(edge0, `${label}: inverted smoothstep(${edge0}, ${edge1}, ...)`).toBeLessThan(edge1);
  }

  expect(glsl, `${label}: unguarded pow(localT, ...)`).not.toMatch(
    /\bpow\(\s*localT\s*,/,
  );
}

describe("GLSL ES portability safety", () => {
  it("contains no inverted smoothstep edges or unguarded pow(localT, ...)", () => {
    const container = new ContainerLayer();
    const containerMat = container.getObject().material;
    assertValidGlslSafety("ContainerLayer vertex", containerMat.vertexShader);
    assertValidGlslSafety(
      "ContainerLayer fragment",
      containerMat.fragmentShader,
    );
    const backdropMat = container.getBackdropObject().material;
    assertValidGlslSafety(
      "ContainerLayer backdrop vertex",
      backdropMat.vertexShader,
    );
    assertValidGlslSafety(
      "ContainerLayer backdrop fragment",
      backdropMat.fragmentShader,
    );
    container.dispose();

    const full = new FullCloudLayer();
    const fullPoints = full.getObject().children[0] as THREE.Points<
      THREE.BufferGeometry,
      THREE.ShaderMaterial
    >;
    assertValidGlslSafety(
      "FullCloudLayer vertex",
      fullPoints.material.vertexShader,
    );
    assertValidGlslSafety(
      "FullCloudLayer fragment",
      fullPoints.material.fragmentShader,
    );
    full.dispose();
  });
});
