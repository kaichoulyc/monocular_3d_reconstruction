const ACCENT_THREE_HEX = {
  amber: 0xf5a623,
  cyan: 0x22d3ee,
  mint: 0x34d399,
  vermilion: 0xff5522,
};

export function getAccentThreeHex(accentKey) {
  return ACCENT_THREE_HEX[accentKey] ?? ACCENT_THREE_HEX.amber;
}

export function resolveHybridSceneUrl(scene) {
  if (!scene || typeof scene !== "object") return null;
  if (typeof scene.hybrid_scene_url === "string" && scene.hybrid_scene_url.trim()) {
    return scene.hybrid_scene_url.trim();
  }
  if (typeof scene.hybrid_url !== "string" || !scene.hybrid_url.trim()) {
    return null;
  }
  const raw = scene.hybrid_url.trim();
  if (raw.endsWith(".json") && !raw.includes("?")) return raw;
  const queryIndex = raw.indexOf("?");
  if (queryIndex === -1) return raw;
  const params = new URLSearchParams(raw.slice(queryIndex + 1));
  return params.get("hybrid") || params.get("scene") || null;
}

export function parseStandaloneHybridParam(search) {
  if (!search || typeof search !== "string") return null;
  const clean = search.startsWith("?") ? search.slice(1) : search;
  const params = new URLSearchParams(clean);
  const url = params.get("hybrid") || params.get("scene");
  return url && url.trim() ? url.trim() : null;
}

export function computeFrontAnchoredZ(frontMaxZ, factor) {
  const safeMaxZ = Number.isFinite(frontMaxZ) ? frontMaxZ : 0;
  const safeFactor = Number.isFinite(factor) ? factor : 1;
  const offset = safeMaxZ * (1.0 - safeFactor);
  return offset === 0 ? 0 : offset;
}

export function computeFlyToCameraPose(boxMin, boxMax, fovYDeg = 45) {
  const cx = (boxMin[0] + boxMax[0]) * 0.5;
  const cy = (boxMin[1] + boxMax[1]) * 0.5;
  const cz = (boxMin[2] + boxMax[2]) * 0.5;
  const dx = Math.max(0.1, boxMax[0] - boxMin[0]);
  const dy = Math.max(0.1, boxMax[1] - boxMin[1]);
  const dz = Math.max(0.1, boxMax[2] - boxMin[2]);
  const radius = Math.hypot(dx, dy, dz) * 0.5;
  const fovRad = (Math.max(15, Math.min(110, fovYDeg)) * Math.PI) / 180;
  const fitDist = radius / Math.sin(fovRad * 0.5);
  const distance = Math.max(fitDist * 1.18, radius * 2.6, 1.5);
  // Subtle elevated 3/4 inspection angle facing from the front (+Z) side.
  const dirX = 0.34;
  const dirY = 0.32;
  const dirZ = 0.884;
  const norm = Math.hypot(dirX, dirY, dirZ);
  return {
    target: [cx, cy, cz],
    position: [
      cx + (dirX / norm) * distance,
      cy + (dirY / norm) * distance,
      cz + (dirZ / norm) * distance,
    ],
  };
}

export function summarizeObjectClasses(objects) {
  if (!Array.isArray(objects) || objects.length === 0) return [];
  const counts = new Map();
  for (const item of objects) {
    const label = String(item?.label || "object").trim().toLowerCase() || "object";
    counts.set(label, (counts.get(label) ?? 0) + 1);
  }
  return [...counts.entries()]
    .map(([label, count]) => ({ label, count }))
    .sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));
}

export function filterHybridObjects(objects, { query = "", classFilter = "all" } = {}) {
  if (!Array.isArray(objects)) return [];
  const normQuery = String(query || "").trim().toLowerCase();
  const normClass = String(classFilter || "all").trim().toLowerCase();
  return objects.filter((item) => {
    const label = String(item?.label || "object").trim().toLowerCase();
    const id = String(item?.id || "").trim().toLowerCase();
    if (normClass !== "all" && label !== normClass) return false;
    if (normQuery && !id.includes(normQuery) && !label.includes(normQuery)) {
      return false;
    }
    return true;
  });
}

export function normalizeDisplayMode(mode, hasSplat) {
  if (mode === "splat" && !hasSplat) return "mesh";
  if (mode === "mesh" || mode === "splat" || mode === "off") return mode;
  return "mesh";
}

export function parsePromptList(raw) {
  if (!raw) return [];
  const pieces = Array.isArray(raw)
    ? raw.flatMap((item) => String(item ?? "").split(/[\r\n,]+/))
    : String(raw).split(/[\r\n,]+/);
  const seen = new Set();
  const out = [];
  for (const piece of pieces) {
    const cleaned = piece.trim();
    const key = cleaned.toLowerCase();
    if (!cleaned || seen.has(key)) continue;
    seen.add(key);
    out.push(cleaned);
  }
  return out;
}

export function summarizePromptGroups(objects) {
  if (!Array.isArray(objects) || objects.length === 0) return [];
  const groups = new Map();
  for (const item of objects) {
    const isPrompt = item?.source === "prompt" || Boolean(item?.isInstance);
    if (!isPrompt) continue;
    const label = String(item?.prompt || item?.label || "prop").trim();
    const key = label.toLowerCase();
    const existing = groups.get(key) ?? {
      key,
      label,
      total: 0,
      enabledCount: 0,
      cutoutCount: 0,
      reconMode: item?.reconMode || (item?.isInstance ? "instanced" : "unique"),
    };
    existing.total += 1;
    if (item.display !== "off") existing.enabledCount += 1;
    if (item.cutoutApplied) existing.cutoutCount += 1;
    groups.set(key, existing);
  }
  return [...groups.values()].sort((a, b) => a.label.localeCompare(b.label));
}

export const HANGING_SWAY_KEYWORDS = [
  "lantern",
  "lamp",
  "flag",
  "banner",
  "curtain",
  "hanging",
  "pendant",
  "chime",
  "streamer",
  "tassel",
  "garland",
];

export const GROUND_SWAY_KEYWORDS = [
  "tree",
  "plant",
  "bush",
  "foliage",
  "leaf",
  "leaves",
  "branch",
  "flower",
  "grass",
  "palm",
  "shrub",
  "vine",
];

export const LIGHT_PROP_KEYWORDS = [
  "lantern",
  "lamp",
  "light",
  "neon",
  "candle",
  "torch",
  "bulb",
  "chandelier",
  "glow",
  "headlight",
  "taillight",
];

export function normalizeObjectTypeKey(item) {
  return String(item?.label || item?.prompt || "object").trim().toLowerCase() || "object";
}

export function isHangingSwayType(text) {
  const low = String(text || "").toLowerCase();
  return HANGING_SWAY_KEYWORDS.some((tok) => low.includes(tok));
}

export function isDefaultWindType(text) {
  const low = String(text || "").toLowerCase();
  return (
    HANGING_SWAY_KEYWORDS.some((tok) => low.includes(tok)) ||
    GROUND_SWAY_KEYWORDS.some((tok) => low.includes(tok))
  );
}

export function isLightPropType(text) {
  const low = String(text || "").toLowerCase();
  return LIGHT_PROP_KEYWORDS.some((tok) => low.includes(tok));
}

export function defaultSwayParams(index = 0) {
  const idx = Math.max(0, Number(index) || 0);
  const amp = Number((0.035 + (0.02 * ((idx * 37) % 10)) / 10).toFixed(4));
  const phase = Number(((idx * 1.6180339) % (2 * Math.PI)).toFixed(4));
  return { amp, phase };
}

export function isObjectWindEnabled(item, windObjectTypes) {
  if (Array.isArray(windObjectTypes)) {
    const allowed = new Set(
      windObjectTypes.map((t) => String(t).trim().toLowerCase()).filter(Boolean),
    );
    return allowed.has(normalizeObjectTypeKey(item));
  }
  return (
    Number(item?.manifestSwayAmp) > 0 ||
    isDefaultWindType(item?.prompt || item?.label || "")
  );
}

export function resolveActiveWindTypes(objects, windObjectTypes) {
  if (Array.isArray(windObjectTypes)) {
    return new Set(
      windObjectTypes.map((t) => String(t).trim().toLowerCase()).filter(Boolean),
    );
  }
  const active = new Set();
  if (!Array.isArray(objects)) return active;
  for (const item of objects) {
    if (isObjectWindEnabled(item, null)) {
      active.add(normalizeObjectTypeKey(item));
    }
  }
  return active;
}

export function appendCacheBust(url, rev) {
  if (!url || !rev) return url;
  const sep = url.includes("?") ? "&" : "?";
  return `${url}${sep}v=${encodeURIComponent(String(rev))}`;
}
