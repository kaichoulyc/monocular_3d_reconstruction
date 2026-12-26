export const GLP1_HEADER_BYTES = 56;
export const GLP1_POINT_STRIDE = 12;
export const GLP1_VERSION = 1;

const GLP1_MAGIC_0 = 0x47; // 'G'
const GLP1_MAGIC_1 = 0x4c; // 'L'
const GLP1_MAGIC_2 = 0x50; // 'P'
const GLP1_MAGIC_3 = 0x31; // '1'
const INV_U16 = 1 / 65535;
const INV_U8 = 1 / 255;

export interface Glp1Header {
  version: number;
  pointCount: number;
  width: number;
  height: number;
  focalPx: number;
  centerDepthM: number;
  boundsMin: [number, number, number];
  boundsScale: [number, number, number];
  flags: number;
}

export interface Glp1Data {
  header: Glp1Header;
  positions: Float32Array;
  colors: Float32Array;
  edgeWeights: Float32Array;
  seeds: Float32Array;
}

export class Glp1ParseError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "Glp1ParseError";
  }
}

export function computePhotoFovYDeg(height: number, focalPx: number): number {
  if (
    !Number.isFinite(height) ||
    !Number.isFinite(focalPx) ||
    height <= 0 ||
    focalPx <= 0
  ) {
    throw new RangeError(
      `computePhotoFovYDeg requires finite positive height and focalPx, got height=${height}, focalPx=${focalPx}.`,
    );
  }
  return (2 * Math.atan((height * 0.5) / focalPx) * 180) / Math.PI;
}

function readHeader(view: DataView, byteLength: number): Glp1Header {
  if (byteLength < GLP1_HEADER_BYTES) {
    throw new Glp1ParseError(
      `GLP1 buffer too short: expected at least ${GLP1_HEADER_BYTES} bytes, got ${byteLength}.`,
    );
  }

  if (
    view.getUint8(0) !== GLP1_MAGIC_0 ||
    view.getUint8(1) !== GLP1_MAGIC_1 ||
    view.getUint8(2) !== GLP1_MAGIC_2 ||
    view.getUint8(3) !== GLP1_MAGIC_3
  ) {
    throw new Glp1ParseError("Invalid GLP1 magic bytes.");
  }

  const version = view.getUint32(4, true);
  if (version !== GLP1_VERSION) {
    throw new Glp1ParseError(
      `Unsupported GLP1 version: expected ${GLP1_VERSION}, got ${version}.`,
    );
  }

  const pointCount = view.getUint32(8, true);
  const width = view.getUint32(12, true);
  const height = view.getUint32(16, true);
  const focalPx = view.getFloat32(20, true);
  const centerDepthM = view.getFloat32(24, true);
  const minX = view.getFloat32(28, true);
  const minY = view.getFloat32(32, true);
  const minZ = view.getFloat32(36, true);
  const scaleX = view.getFloat32(40, true);
  const scaleY = view.getFloat32(44, true);
  const scaleZ = view.getFloat32(48, true);
  const flags = view.getUint32(52, true);

  const numericHeader = [
    focalPx,
    centerDepthM,
    minX,
    minY,
    minZ,
    scaleX,
    scaleY,
    scaleZ,
  ];
  if (!numericHeader.every(Number.isFinite)) {
    throw new Glp1ParseError("GLP1 header contains non-finite float values.");
  }
  if (width === 0) {
    throw new Glp1ParseError("GLP1 header width must be positive.");
  }
  if (height === 0) {
    throw new Glp1ParseError("GLP1 header height must be positive.");
  }
  if (focalPx <= 0) {
    throw new Glp1ParseError("GLP1 header focalPx must be positive.");
  }
  if (centerDepthM <= 0) {
    throw new Glp1ParseError("GLP1 header centerDepthM must be positive.");
  }
  if (scaleX < 0 || scaleY < 0 || scaleZ < 0) {
    throw new Glp1ParseError("GLP1 header boundsScale must be non-negative.");
  }

  return {
    version,
    pointCount,
    width,
    height,
    focalPx,
    centerDepthM,
    boundsMin: [minX, minY, minZ],
    boundsScale: [scaleX, scaleY, scaleZ],
    flags,
  };
}

export function parseGlp1(buffer: ArrayBuffer): Glp1Data {
  const view = new DataView(buffer);
  const header = readHeader(view, buffer.byteLength);
  const expectedBytes =
    GLP1_HEADER_BYTES + header.pointCount * GLP1_POINT_STRIDE;

  if (buffer.byteLength < expectedBytes) {
    throw new Glp1ParseError(
      `GLP1 payload truncated: expected ${expectedBytes} bytes for ${header.pointCount} points, got ${buffer.byteLength}.`,
    );
  }

  const count = header.pointCount;
  const positions = new Float32Array(count * 3);
  const colors = new Float32Array(count * 3);
  const edgeWeights = new Float32Array(count);
  const seeds = new Float32Array(count);

  const [minX, minY, minZ] = header.boundsMin;
  const [scaleX, scaleY, scaleZ] = header.boundsScale;

  let offset = GLP1_HEADER_BYTES;
  for (let i = 0; i < count; i++) {
    const i3 = i * 3;
    positions[i3] = minX + view.getUint16(offset, true) * INV_U16 * scaleX;
    positions[i3 + 1] =
      minY + view.getUint16(offset + 2, true) * INV_U16 * scaleY;
    positions[i3 + 2] =
      minZ + view.getUint16(offset + 4, true) * INV_U16 * scaleZ;

    colors[i3] = view.getUint8(offset + 6) * INV_U8;
    colors[i3 + 1] = view.getUint8(offset + 7) * INV_U8;
    colors[i3 + 2] = view.getUint8(offset + 8) * INV_U8;

    edgeWeights[i] = view.getUint8(offset + 9) * INV_U8;
    seeds[i] = view.getUint16(offset + 10, true) * INV_U16;
    offset += GLP1_POINT_STRIDE;
  }

  return { header, positions, colors, edgeWeights, seeds };
}

export async function loadGlp1(url: string): Promise<Glp1Data> {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to fetch GLP1 (${response.status}): ${url}`);
  }
  const buffer = await response.arrayBuffer();
  return parseGlp1(buffer);
}

export class FullCloudLruCache<T> {
  private readonly maxEntries: number;
  private readonly onEvict?: (value: T, key: string) => void;
  private readonly entries = new Map<string, T>();

  constructor(maxEntries = 3, onEvict?: (value: T, key: string) => void) {
    if (!Number.isInteger(maxEntries) || maxEntries < 1) {
      throw new RangeError(
        `FullCloudLruCache maxEntries must be a positive integer, got ${maxEntries}.`,
      );
    }
    this.maxEntries = maxEntries;
    this.onEvict = onEvict;
  }

  get size(): number {
    return this.entries.size;
  }

  has(key: string): boolean {
    return this.entries.has(key);
  }

  get(key: string): T | undefined {
    const value = this.entries.get(key);
    if (value === undefined) {
      return undefined;
    }
    this.entries.delete(key);
    this.entries.set(key, value);
    return value;
  }

  set(key: string, value: T): void {
    if (this.entries.has(key)) {
      const previous = this.entries.get(key) as T;
      this.entries.delete(key);
      if (previous !== value) {
        this.onEvict?.(previous, key);
      }
    }
    this.entries.set(key, value);

    while (this.entries.size > this.maxEntries) {
      const oldestKey = this.entries.keys().next().value;
      if (oldestKey === undefined) {
        break;
      }
      const evicted = this.entries.get(oldestKey) as T;
      this.entries.delete(oldestKey);
      this.onEvict?.(evicted, oldestKey);
    }
  }

  delete(key: string): boolean {
    const value = this.entries.get(key);
    if (value === undefined) {
      return false;
    }
    this.entries.delete(key);
    this.onEvict?.(value, key);
    return true;
  }

  clear(): void {
    for (const [key, value] of this.entries.entries()) {
      this.onEvict?.(value, key);
    }
    this.entries.clear();
  }
}
