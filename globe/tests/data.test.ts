import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it, vi } from "vitest";
import {
  computePhotoFovYDeg,
  FullCloudLruCache,
  GLP1_HEADER_BYTES,
  GLP1_POINT_STRIDE,
  Glp1ParseError,
  parseGlp1,
} from "../src/data/glp1";
import {
  EDOT_HEADER_BYTES,
  EarthDotsParseError,
  parseEarthDots,
} from "../src/data/earthDots";
import {
  resolveAssetUrl,
  resolveManifestAssetUrl,
} from "../src/data/manifestLoader";

interface Glp1FixturePoint {
  qx: number;
  qy: number;
  qz: number;
  r: number;
  g: number;
  b: number;
  edgeWeight: number;
  seed: number;
}

function makeGlp1Buffer(
  points: Glp1FixturePoint[],
  options?: {
    version?: number;
    magic?: string;
    boundsMin?: [number, number, number];
    boundsScale?: [number, number, number];
    focalPx?: number;
    centerDepthM?: number;
    width?: number;
    height?: number;
  },
): ArrayBuffer {
  const count = points.length;
  const buf = new ArrayBuffer(GLP1_HEADER_BYTES + count * GLP1_POINT_STRIDE);
  const view = new DataView(buf);
  const magic = options?.magic ?? "GLP1";
  for (let i = 0; i < 4; i++) {
    view.setUint8(i, magic.charCodeAt(i));
  }
  view.setUint32(4, options?.version ?? 1, true);
  view.setUint32(8, count, true);
  view.setUint32(12, options?.width ?? 1024, true);
  view.setUint32(16, options?.height ?? 768, true);
  view.setFloat32(20, options?.focalPx ?? 900, true);
  view.setFloat32(24, options?.centerDepthM ?? 3.0, true);
  const [minX, minY, minZ] = options?.boundsMin ?? [-1, -2, -5];
  const [scaleX, scaleY, scaleZ] = options?.boundsScale ?? [2, 4, 2];
  view.setFloat32(28, minX, true);
  view.setFloat32(32, minY, true);
  view.setFloat32(36, minZ, true);
  view.setFloat32(40, scaleX, true);
  view.setFloat32(44, scaleY, true);
  view.setFloat32(48, scaleZ, true);
  view.setUint32(52, 0, true);

  let offset = GLP1_HEADER_BYTES;
  for (const pt of points) {
    view.setUint16(offset, pt.qx, true);
    view.setUint16(offset + 2, pt.qy, true);
    view.setUint16(offset + 4, pt.qz, true);
    view.setUint8(offset + 6, pt.r);
    view.setUint8(offset + 7, pt.g);
    view.setUint8(offset + 8, pt.b);
    view.setUint8(offset + 9, pt.edgeWeight);
    view.setUint16(offset + 10, pt.seed, true);
    offset += GLP1_POINT_STRIDE;
  }
  return buf;
}

function makeEdotBuffer(
  coords: Array<[number, number, number]>,
  options?: { magic?: string; version?: number },
): ArrayBuffer {
  const buf = new ArrayBuffer(EDOT_HEADER_BYTES + coords.length * 12);
  const view = new DataView(buf);
  const magic = options?.magic ?? "EDOT";
  for (let i = 0; i < 4; i++) {
    view.setUint8(i, magic.charCodeAt(i));
  }
  view.setUint32(4, options?.version ?? 1, true);
  view.setUint32(8, coords.length, true);
  view.setUint32(12, 0, true);
  let offset = EDOT_HEADER_BYTES;
  for (const [x, y, z] of coords) {
    view.setFloat32(offset, x, true);
    view.setFloat32(offset + 4, y, true);
    view.setFloat32(offset + 8, z, true);
    offset += 12;
  }
  return buf;
}

describe("parseGlp1", () => {
  it("decodes header, positions, sRGB colors, edgeWeights, and seeds accurately", () => {
    const buf = makeGlp1Buffer([
      {
        qx: 0,
        qy: 32768,
        qz: 65535,
        r: 230,
        g: 255,
        b: 246,
        edgeWeight: 255,
        seed: 0,
      },
      {
        qx: 65535,
        qy: 0,
        qz: 0,
        r: 53,
        g: 214,
        b: 160,
        edgeWeight: 128,
        seed: 65535,
      },
    ]);

    const parsed = parseGlp1(buf);
    expect(parsed.header.version).toBe(1);
    expect(parsed.header.pointCount).toBe(2);
    expect(parsed.header.width).toBe(1024);
    expect(parsed.header.height).toBe(768);
    expect(parsed.header.focalPx).toBeCloseTo(900, 4);
    expect(parsed.header.centerDepthM).toBeCloseTo(3.0, 4);

    // Point 0 position: [-1, -2 + 4*(32768/65535), -5 + 2]
    expect(parsed.positions[0]).toBeCloseTo(-1, 4);
    expect(parsed.positions[1]).toBeCloseTo(-2 + 4 * (32768 / 65535), 4);
    expect(parsed.positions[2]).toBeCloseTo(-3, 4);

    // Point 1 position: [1, -2, -5]
    expect(parsed.positions[3]).toBeCloseTo(1, 4);
    expect(parsed.positions[4]).toBeCloseTo(-2, 4);
    expect(parsed.positions[5]).toBeCloseTo(-5, 4);

    // sRGB colors normalized to [0, 1]
    expect(parsed.colors[0]).toBeCloseTo(230 / 255, 4);
    expect(parsed.colors[1]).toBeCloseTo(1, 4);
    expect(parsed.colors[2]).toBeCloseTo(246 / 255, 4);
    expect(parsed.colors[3]).toBeCloseTo(53 / 255, 4);
    expect(parsed.colors[4]).toBeCloseTo(214 / 255, 4);
    expect(parsed.colors[5]).toBeCloseTo(160 / 255, 4);

    // Edge weights and seeds
    expect(parsed.edgeWeights[0]).toBeCloseTo(1.0, 4);
    expect(parsed.edgeWeights[1]).toBeCloseTo(128 / 255, 4);
    expect(parsed.seeds[0]).toBeCloseTo(0.0, 4);
    expect(parsed.seeds[1]).toBeCloseTo(1.0, 4);
  });

  it("throws Glp1ParseError on short header, wrong magic, bad version, or truncated payload", () => {
    expect(() => parseGlp1(new ArrayBuffer(12))).toThrow(Glp1ParseError);
    expect(() =>
      parseGlp1(makeGlp1Buffer([], { magic: "NOPE" })),
    ).toThrow(Glp1ParseError);
    expect(() =>
      parseGlp1(makeGlp1Buffer([], { version: 99 })),
    ).toThrow(Glp1ParseError);

    const valid = makeGlp1Buffer([
      { qx: 0, qy: 0, qz: 0, r: 1, g: 2, b: 3, edgeWeight: 0, seed: 0 },
      { qx: 0, qy: 0, qz: 0, r: 1, g: 2, b: 3, edgeWeight: 0, seed: 0 },
    ]);
    expect(() => parseGlp1(valid.slice(0, valid.byteLength - 4))).toThrow(
      Glp1ParseError,
    );
  });

  it("throws Glp1ParseError on non-finite header floats", () => {
    const buf = makeGlp1Buffer([]);
    const view = new DataView(buf);
    view.setFloat32(28, Number.NaN, true);
    expect(() => parseGlp1(buf)).toThrow(Glp1ParseError);
  });

  it("throws Glp1ParseError on non-positive width, height, focalPx, or centerDepthM", () => {
    expect(() => parseGlp1(makeGlp1Buffer([], { width: 0 }))).toThrow(
      Glp1ParseError,
    );
    expect(() => parseGlp1(makeGlp1Buffer([], { height: 0 }))).toThrow(
      Glp1ParseError,
    );
    expect(() => parseGlp1(makeGlp1Buffer([], { focalPx: 0 }))).toThrow(
      Glp1ParseError,
    );
    expect(() => parseGlp1(makeGlp1Buffer([], { focalPx: -120 }))).toThrow(
      Glp1ParseError,
    );
    expect(() => parseGlp1(makeGlp1Buffer([], { centerDepthM: 0 }))).toThrow(
      Glp1ParseError,
    );
    expect(() => parseGlp1(makeGlp1Buffer([], { centerDepthM: -2.5 }))).toThrow(
      Glp1ParseError,
    );
  });
});

describe("computePhotoFovYDeg", () => {
  it("computes vertical pinhole FOV matching 2 * atan((h/2)/f)", () => {
    const expected = (2 * Math.atan(384 / 900) * 180) / Math.PI;
    expect(computePhotoFovYDeg(768, 900)).toBeCloseTo(expected, 6);
    expect(computePhotoFovYDeg(1000, 500)).toBeCloseTo(90, 6);
  });

  it("rejects non-positive or non-finite inputs", () => {
    expect(() => computePhotoFovYDeg(0, 900)).toThrow(RangeError);
    expect(() => computePhotoFovYDeg(-768, 900)).toThrow(RangeError);
    expect(() => computePhotoFovYDeg(768, 0)).toThrow(RangeError);
    expect(() => computePhotoFovYDeg(768, -900)).toThrow(RangeError);
    expect(() => computePhotoFovYDeg(Number.NaN, 900)).toThrow(RangeError);
    expect(() => computePhotoFovYDeg(768, Number.POSITIVE_INFINITY)).toThrow(
      RangeError,
    );
  });
});

describe("FullCloudLruCache", () => {
  it("evicts least-recently-used entry beyond capacity 3 and invokes onEvict once", () => {
    const onEvict = vi.fn();
    const cache = new FullCloudLruCache<string>(3, onEvict);

    cache.set("a", "cloud-a");
    cache.set("b", "cloud-b");
    cache.set("c", "cloud-c");
    expect(cache.size).toBe(3);

    // Touch "a" so "b" becomes least recently used
    expect(cache.get("a")).toBe("cloud-a");

    // 4th insert should evict "b"
    cache.set("d", "cloud-d");
    expect(cache.size).toBe(3);
    expect(cache.has("b")).toBe(false);
    expect(cache.has("a")).toBe(true);
    expect(cache.has("c")).toBe(true);
    expect(cache.has("d")).toBe(true);
    expect(onEvict).toHaveBeenCalledTimes(1);
    expect(onEvict).toHaveBeenCalledWith("cloud-b", "b");

    // 5th insert should evict "c"
    cache.set("e", "cloud-e");
    expect(onEvict).toHaveBeenCalledTimes(2);
    expect(onEvict).toHaveBeenLastCalledWith("cloud-c", "c");

    // Updating an existing key disposes the replaced value once if different
    cache.set("a", "cloud-a-v2");
    expect(onEvict).toHaveBeenCalledTimes(3);
    expect(onEvict).toHaveBeenLastCalledWith("cloud-a", "a");

    cache.clear();
    expect(cache.size).toBe(0);
    expect(onEvict).toHaveBeenCalledTimes(6);
  });
});

describe("parseEarthDots", () => {
  it("parses valid EDOT buffers and rejects corrupt payloads", () => {
    const buf = makeEdotBuffer([
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, -1],
    ]);
    const parsed = parseEarthDots(buf);
    expect(parsed.count).toBe(3);
    expect(parsed.positions.length).toBe(9);
    expect(parsed.positions[0]).toBeCloseTo(1, 5);
    expect(parsed.positions[4]).toBeCloseTo(1, 5);
    expect(parsed.positions[8]).toBeCloseTo(-1, 5);

    expect(() => parseEarthDots(new ArrayBuffer(8))).toThrow(
      EarthDotsParseError,
    );
    expect(() =>
      parseEarthDots(makeEdotBuffer([], { magic: "BAD!" })),
    ).toThrow(EarthDotsParseError);
    expect(() =>
      parseEarthDots(makeEdotBuffer([], { version: 2 })),
    ).toThrow(EarthDotsParseError);
    expect(() => parseEarthDots(buf.slice(0, buf.byteLength - 4))).toThrow(
      EarthDotsParseError,
    );
  });

  it("parses committed globe/public/data/earth_dots.bin with ~35k unit-length vectors", () => {
    const filePath = resolve(__dirname, "../public/data/earth_dots.bin");
    const raw = readFileSync(filePath);
    const arrayBuffer = raw.buffer.slice(
      raw.byteOffset,
      raw.byteOffset + raw.byteLength,
    );
    const dots = parseEarthDots(arrayBuffer);

    expect(dots.count).toBeGreaterThanOrEqual(30_000);
    expect(dots.count).toBeLessThanOrEqual(40_000);
    expect(dots.positions.length).toBe(dots.count * 3);

    for (let i = 0; i < dots.count; i++) {
      const x = dots.positions[i * 3];
      const y = dots.positions[i * 3 + 1];
      const z = dots.positions[i * 3 + 2];
      const len = Math.hypot(x, y, z);
      expect(Math.abs(len - 1.0)).toBeLessThan(1e-3);
    }
  });
});

describe("resolveAssetUrl", () => {
  it("resolves relative paths against BASE_URL cleanly", () => {
    expect(resolveAssetUrl("data/manifest.json", "/")).toBe(
      "/data/manifest.json",
    );
    expect(resolveAssetUrl("/data/manifest.json", "/globe/")).toBe(
      "/globe/data/manifest.json",
    );
    expect(resolveAssetUrl("data/earth_dots.bin", "./")).toBe(
      "./data/earth_dots.bin",
    );
    expect(resolveAssetUrl("./data/earth_dots.bin", "/app")).toBe(
      "/app/data/earth_dots.bin",
    );
  });

  it("resolves manifest-relative GLP1 paths inside data/ without duplicating prefix", () => {
    expect(
      resolveManifestAssetUrl(
        "places/kyoto-gion/a_mini.glp1",
        "data/manifest.json",
        "./",
      ),
    ).toBe("./data/places/kyoto-gion/a_mini.glp1");
    expect(
      resolveManifestAssetUrl(
        "places/kyoto-gion/a_full.glp1",
        "data/manifest.json",
        "/globe/",
      ),
    ).toBe("/globe/data/places/kyoto-gion/a_full.glp1");
    expect(
      resolveManifestAssetUrl(
        "data/places/kyoto-gion/a_mini.glp1",
        "data/manifest.json",
        "./",
      ),
    ).toBe("./data/places/kyoto-gion/a_mini.glp1");
    expect(
      resolveManifestAssetUrl(
        "https://cdn.example.com/clouds/a_mini.glp1",
        "data/manifest.json",
        "./",
      ),
    ).toBe("https://cdn.example.com/clouds/a_mini.glp1");
  });
});
