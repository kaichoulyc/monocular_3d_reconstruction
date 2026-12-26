/**
 * Centralized Obsidian & Warm Amber visual palette shared across WebGL shaders,
 * renderer clear color, and Director video-export backdrop interpolation.
 */
export const GLOBE_THEME = {
  bgGlobeHex: "#08080a",
  bgGlobeRgb: [0x08, 0x08, 0x0a] as const,
  earthFrontHex: "#d6d2c8",
  earthBackHex: "#35322d",
  earthAccentHex: "#e0a458",
  shellBodyHex: "#0f0e0d",
  shellRimHex: "#e0a458",
  arcHex: "#e0a458",
  containerBackdropHex: "#0e0c0a",
  containerBackdropAlpha: 0.82,
  containerBorderHex: "#e0a458",
  flightHighlightHex: "#f7d399",
  flightAccentHex: "#e0a458",
} as const;
