import { GLOBE_THEME } from "../scene/theme";
import type { FinaleDurations, SceneEvalState } from "../types/state";

export type ExportPreset = "1080p" | "vertical" | "1440p" | "4k" | "match";

export interface ExportDimensions {
  width: number;
  height: number;
}

export interface FinaleEvalContext {
  placeId?: string | null;
  photoId?: string | null;
  targetLatDeg?: number;
  targetLonDeg?: number;
  startGlobeDistance?: number;
  endGlobeDistance?: number;
  outroSpinDeg?: number;
  bridgeFromBlack?: boolean;
  showArcs?: boolean;
  showPlacePillOnGlobe?: boolean;
  livingShiftEnabled?: boolean;
  cameraArcDeg?: number;
}

export const DEFAULT_FINALE_DURATIONS: FinaleDurations = {
  holdFullSec: 0.5,
  collapseToContainerSec: 1.8,
  containerHoldSec: 2.0,
  mergeToPinSec: 2.6,
  outroSpinSec: 3.1,
};

export const FINALE_IMPACT_RIPPLE_THRESHOLD = 0.92;
export const FINALE_CONTAINER_FADE_END_FRAC = 0.15;
export const FINALE_HURRICANE_START_FRAC = 0.2;
export const FINALE_PULLBACK_START_FRAC = 0.34;

const BLACK_RGB: readonly [number, number, number] = [0x00, 0x00, 0x00];
const GLOBE_BG_RGB: readonly [number, number, number] = GLOBE_THEME.bgGlobeRgb;
const CONTAINER_EARTH_DIM = 0.35;
const DEFAULT_START_GLOBE_DIST = 2.65;
const DEFAULT_END_GLOBE_DIST = 3.55;
const MAX_GLOBE_DIST = 4.6;
const DEFAULT_OUTRO_SPIN_DEG = 26;

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function clamp01(value: number): number {
  return clamp(value, 0, 1);
}

function smoothstep(edge0: number, edge1: number, x: number): number {
  const t = clamp01((x - edge0) / Math.max(edge1 - edge0, 1e-6));
  return t * t * (3 - 2 * t);
}

function normalizeLonDeg(lonDeg: number): number {
  let lon = (((lonDeg + 180) % 360) + 360) % 360 - 180;
  if (lon === -180 && lonDeg > 0) {
    lon = 180;
  }
  return Object.is(lon, -0) ? 0 : lon;
}

function toEvenPositiveInt(value: number): number {
  if (!Number.isFinite(value) || value <= 2) {
    return 2;
  }
  const rounded = Math.max(2, Math.round(value));
  return Math.max(2, rounded - (rounded % 2));
}

function toHexByte(value: number): string {
  return clamp(Math.round(value), 0, 255).toString(16).padStart(2, "0");
}

/**
 * Linearly interpolates the backdrop hex color from #000000 (blend = 0)
 * to #08080a (blend = 1).
 */
export function interpolateFinaleBgHex(blend: number): string {
  const t = clamp01(blend);
  const r = BLACK_RGB[0] + (GLOBE_BG_RGB[0] - BLACK_RGB[0]) * t;
  const g = BLACK_RGB[1] + (GLOBE_BG_RGB[1] - BLACK_RGB[1]) * t;
  const b = BLACK_RGB[2] + (GLOBE_BG_RGB[2] - BLACK_RGB[2]) * t;
  return `#${toHexByte(r)}${toHexByte(g)}${toHexByte(b)}`;
}

/**
 * Resolves output video dimensions for an export preset, guaranteeing even
 * positive integers required by H.264 YUV420 encoding.
 */
export function resolveExportDims(
  preset: ExportPreset,
  photoWidth: number,
  photoHeight: number,
): ExportDimensions {
  switch (preset) {
    case "1080p":
      return { width: 1920, height: 1080 };
    case "vertical":
      return { width: 1080, height: 1920 };
    case "1440p":
      return { width: 2560, height: 1440 };
    case "4k":
      return { width: 3840, height: 2160 };
    case "match":
      return {
        width: toEvenPositiveInt(photoWidth),
        height: toEvenPositiveInt(photoHeight),
      };
  }
}

/**
 * Returns the total deterministic duration (in seconds) of the finale timeline.
 */
export function getTotalFinaleDuration(durations: FinaleDurations): number {
  return (
    Math.max(0, durations.holdFullSec) +
    Math.max(0, durations.collapseToContainerSec) +
    Math.max(0, durations.containerHoldSec) +
    Math.max(0, durations.mergeToPinSec) +
    Math.max(0, durations.outroSpinSec)
  );
}

/**
 * Pure deterministic evaluator mapping scalar `timeSec` and phase durations
 * to the complete `SceneEvalState` rendered by `GlobeApp.renderAtEvalState`.
 */
export function evaluateFinaleState(
  timeSec: number,
  durations: FinaleDurations,
  context?: FinaleEvalContext,
): SceneEvalState {
  const holdFull = Math.max(0, durations.holdFullSec);
  const collapse = Math.max(0, durations.collapseToContainerSec);
  const containerHold = Math.max(0, durations.containerHoldSec);
  const merge = Math.max(0, durations.mergeToPinSec);
  const outro = Math.max(0, durations.outroSpinSec);

  const t0 = holdFull;
  const t1 = t0 + collapse;
  const t2 = t1 + containerHold;
  const t3 = t2 + merge;
  const total = t3 + outro;

  const t = clamp(timeSec, 0, total);
  const bridgeFromBlack = context?.bridgeFromBlack ?? true;
  const showArcs = context?.showArcs ?? true;
  const showPlacePill = Boolean(context?.showPlacePillOnGlobe);
  const livingShiftEnabled = context?.livingShiftEnabled ?? true;
  const targetLat = context?.targetLatDeg ?? 0;
  const targetLon = normalizeLonDeg(context?.targetLonDeg ?? 0);
  const startDist = context?.startGlobeDistance ?? DEFAULT_START_GLOBE_DIST;
  const endDist = context?.endGlobeDistance ?? DEFAULT_END_GLOBE_DIST;
  const outroSpinDeg = context?.outroSpinDeg ?? DEFAULT_OUTRO_SPIN_DEG;
  const cameraArcDeg = context?.cameraArcDeg ?? 0;

  const shared: Omit<
    SceneEvalState,
    | "level"
    | "phase"
    | "backdropBlend"
    | "bgHex"
    | "earthVisible"
    | "earthFrozen"
    | "earthDimFactor"
    | "globeRotLonDeg"
    | "globeDistance"
    | "showBeacons"
    | "containerVisible"
    | "containerOpacity"
    | "mergeProgress"
    | "collapseProgress"
    | "fullVisible"
    | "fullOpacity"
    | "impactRippleActive"
  > = {
    timeSec: t,
    hideChrome: true,
    globeRotLatDeg: targetLat,
    showArcs,
    livingShiftEnabled,
    activePlaceId: context?.placeId ?? null,
    activePhotoId: context?.photoId ?? null,
    cameraArcDeg,
  };

  if (t < t0) {
    const backdropBlend = bridgeFromBlack ? 0 : 1;
    return {
      ...shared,
      level: "full",
      phase: "hold_full",
      backdropBlend,
      bgHex: interpolateFinaleBgHex(backdropBlend),
      earthVisible: false,
      earthFrozen: true,
      earthDimFactor: CONTAINER_EARTH_DIM,
      globeRotLonDeg: targetLon,
      globeDistance: startDist,
      showBeacons: false,
      containerVisible: false,
      containerOpacity: 0,
      mergeProgress: 0,
      collapseProgress: 0,
      fullVisible: true,
      fullOpacity: 1,
      livingShiftEnabled: false,
      cameraArcDeg: 0,
      impactRippleActive: false,
    };
  }

  if (t < t1) {
    const u = clamp01((t - t0) / Math.max(collapse, 1e-6));
    const eased = smoothstep(0, 1, u);
    const backdropBlend = bridgeFromBlack ? smoothstep(0, 0.75, u) : 1;
    return {
      ...shared,
      level: "container",
      phase: "collapse_to_container",
      backdropBlend,
      bgHex: interpolateFinaleBgHex(backdropBlend),
      earthVisible: true,
      earthFrozen: true,
      earthDimFactor: 1.0 + (CONTAINER_EARTH_DIM - 1.0) * smoothstep(0, 0.4, u),
      globeRotLonDeg: targetLon,
      globeDistance: startDist,
      showBeacons: false,
      containerVisible: true,
      containerOpacity: smoothstep(0.35, 0.95, u),
      mergeProgress: 0,
      collapseProgress: eased,
      fullVisible: true,
      fullOpacity: 1 - smoothstep(0.55, 1, u),
      impactRippleActive: false,
    };
  }

  if (t < t2) {
    return {
      ...shared,
      level: "container",
      phase: "container_hold",
      backdropBlend: 1,
      bgHex: interpolateFinaleBgHex(1),
      earthVisible: true,
      earthFrozen: true,
      earthDimFactor: CONTAINER_EARTH_DIM,
      globeRotLonDeg: targetLon,
      globeDistance: startDist,
      showBeacons: false,
      containerVisible: true,
      containerOpacity: 1,
      mergeProgress: 0,
      collapseProgress: 1,
      fullVisible: false,
      fullOpacity: 0,
      impactRippleActive: false,
    };
  }

  if (t < t3) {
    const u = clamp01((t - t2) / Math.max(merge, 1e-6));
    const containerOpacity = 1 - smoothstep(0, FINALE_CONTAINER_FADE_END_FRAC, u);
    const mergeProgress = clamp01(
      (u - FINALE_HURRICANE_START_FRAC) / (1 - FINALE_HURRICANE_START_FRAC),
    );
    const distAlpha = smoothstep(FINALE_PULLBACK_START_FRAC, 1, u);
    const globeDistance = startDist + (endDist - startDist) * distAlpha;
    return {
      ...shared,
      level: "globe",
      phase: "merge_to_pin",
      backdropBlend: 1,
      bgHex: interpolateFinaleBgHex(1),
      earthVisible: true,
      earthFrozen: false,
      earthDimFactor: CONTAINER_EARTH_DIM * (1 - smoothstep(0, 0.28, u)),
      globeRotLonDeg: targetLon,
      globeDistance,
      containerAnchorDistance: startDist,
      showBeacons: false,
      containerVisible: true,
      containerOpacity,
      mergeProgress,
      collapseProgress: 0,
      fullVisible: false,
      fullOpacity: 0,
      impactRippleActive: mergeProgress >= FINALE_IMPACT_RIPPLE_THRESHOLD,
    };
  }

  const u = outro > 0 ? clamp01((t - t3) / outro) : 1;
  const globeDistance = Math.min(MAX_GLOBE_DIST, endDist + 0.18 * smoothstep(0, 1, u));
  return {
    ...shared,
    level: "globe",
    phase: "outro_spin",
    backdropBlend: 1,
    bgHex: interpolateFinaleBgHex(1),
    earthVisible: true,
    earthFrozen: false,
    earthDimFactor: 0,
    globeRotLonDeg: normalizeLonDeg(targetLon + outroSpinDeg * u),
    globeDistance,
    showBeacons: showPlacePill,
    containerVisible: false,
    containerOpacity: 0,
    mergeProgress: 1,
    collapseProgress: 0,
    fullVisible: false,
    fullOpacity: 0,
    impactRippleActive: true,
  };
}
