import { resolveAssetUrl } from "./manifestLoader";

export const EDOT_HEADER_BYTES = 16;
export const EDOT_POINT_STRIDE = 12;
export const EDOT_VERSION = 1;

const EDOT_MAGIC_0 = 0x45; // 'E'
const EDOT_MAGIC_1 = 0x44; // 'D'
const EDOT_MAGIC_2 = 0x4f; // 'O'
const EDOT_MAGIC_3 = 0x54; // 'T'

export interface EarthDotsData {
  version: number;
  count: number;
  flags: number;
  positions: Float32Array;
}

export class EarthDotsParseError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "EarthDotsParseError";
  }
}

export function parseEarthDots(buffer: ArrayBuffer): EarthDotsData {
  if (buffer.byteLength < EDOT_HEADER_BYTES) {
    throw new EarthDotsParseError(
      `EDOT buffer too short: expected at least ${EDOT_HEADER_BYTES} bytes, got ${buffer.byteLength}.`,
    );
  }

  const view = new DataView(buffer);
  if (
    view.getUint8(0) !== EDOT_MAGIC_0 ||
    view.getUint8(1) !== EDOT_MAGIC_1 ||
    view.getUint8(2) !== EDOT_MAGIC_2 ||
    view.getUint8(3) !== EDOT_MAGIC_3
  ) {
    throw new EarthDotsParseError("Invalid EDOT magic bytes.");
  }

  const version = view.getUint32(4, true);
  if (version !== EDOT_VERSION) {
    throw new EarthDotsParseError(
      `Unsupported EDOT version: expected ${EDOT_VERSION}, got ${version}.`,
    );
  }

  const count = view.getUint32(8, true);
  const flags = view.getUint32(12, true);
  const expectedBytes = EDOT_HEADER_BYTES + count * EDOT_POINT_STRIDE;

  if (buffer.byteLength < expectedBytes) {
    throw new EarthDotsParseError(
      `EDOT payload truncated: expected ${expectedBytes} bytes for ${count} dots, got ${buffer.byteLength}.`,
    );
  }

  const positions = new Float32Array(count * 3);
  let offset = EDOT_HEADER_BYTES;
  for (let i = 0; i < count * 3; i++) {
    const val = view.getFloat32(offset, true);
    if (!Number.isFinite(val)) {
      throw new EarthDotsParseError(
        `EDOT payload contains non-finite coordinate at float index ${i}.`,
      );
    }
    positions[i] = val;
    offset += 4;
  }

  return { version, count, flags, positions };
}

export async function loadEarthDots(
  relativePath = "data/earth_dots.bin",
): Promise<EarthDotsData> {
  const url = resolveAssetUrl(relativePath);
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(
      `Failed to fetch earth dots (${response.status}): ${url}`,
    );
  }
  const buffer = await response.arrayBuffer();
  return parseEarthDots(buffer);
}
