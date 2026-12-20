export const ACCENT_PRESETS = [
  {
    key: "amber",
    label: "Cine Amber",
    hex: "#f5a623",
    lightHex: "#c97a08",
    threeHex: 0xf5a623,
  },
  {
    key: "cyan",
    label: "Electric Cyan",
    hex: "#22d3ee",
    lightHex: "#0891b2",
    threeHex: 0x22d3ee,
  },
  {
    key: "mint",
    label: "Rangefinder Mint",
    hex: "#34d399",
    lightHex: "#059669",
    threeHex: 0x34d399,
  },
  {
    key: "vermilion",
    label: "Signal Vermilion",
    hex: "#ff5522",
    lightHex: "#dc380e",
    threeHex: 0xff5522,
  },
];

const ACCENT_MAP = new Map(ACCENT_PRESETS.map((preset) => [preset.key, preset]));

export function isValidAccent(key) {
  return ACCENT_MAP.has(key);
}

export function getAccentPreset(key) {
  return ACCENT_MAP.get(key) ?? ACCENT_PRESETS[0];
}

export function getInitialTheme() {
  try {
    return localStorage.getItem("splat-theme") !== "light";
  } catch {
    return true;
  }
}

export function getInitialAccent() {
  try {
    const saved = localStorage.getItem("splat-accent");
    return isValidAccent(saved) ? saved : "amber";
  } catch {
    return "amber";
  }
}

export function applyTheme(dark) {
  document.documentElement.classList.toggle("dark", Boolean(dark));
  try {
    localStorage.setItem("splat-theme", dark ? "dark" : "light");
  } catch {
    // Storage may be unavailable in private browsing contexts.
  }
}

export function applyAccent(accentKey) {
  const safeKey = isValidAccent(accentKey) ? accentKey : "amber";
  document.documentElement.dataset.accent = safeKey;
  try {
    localStorage.setItem("splat-accent", safeKey);
  } catch {
    // Storage may be unavailable in private browsing contexts.
  }
  return safeKey;
}
