import { useState } from "react";
import {
  Cloud,
  Droplets,
  Flame,
  Lamp,
  Loader2,
  Pause,
  Play,
  Plus,
  Save,
  Trash2,
  Video,
} from "lucide-react";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";

const LIGHT_PRESETS = [
  "lantern_flicker",
  "headlight_flare",
  "taillight_glow",
  "streetlight_shimmer",
  "traffic_blink",
  "steady",
];

function rgbToHex(rgb) {
  const c = (v) =>
    Math.max(0, Math.min(255, Math.round((Number(v) || 0) * 255)))
      .toString(16)
      .padStart(2, "0");
  return `#${c(rgb?.[0])}${c(rgb?.[1])}${c(rgb?.[2])}`;
}

function hexToRgb(hex) {
  const h = (hex || "#ff8040").replace("#", "");
  if (h.length !== 6) return [1, 0.5, 0.25];
  return [
    parseInt(h.slice(0, 2), 16) / 255,
    parseInt(h.slice(2, 4), 16) / 255,
    parseInt(h.slice(4, 6), 16) / 255,
  ];
}

export default function EffectsPanel({
  effects,
  playing,
  placingLight,
  busyTask,
  aiAvailable,
  selectedLightId,
  onTogglePlay,
  onTogglePlaceLight,
  onSelectLight,
  onChangeEffects,
  onSaveEffects,
  onAutoSky,
  onAutoLights,
  onExtractProps,
  onAutoWater,
  onAiWaterFlow,
  onOpenFlowBrush,
  onExportLoopMp4,
  instanceCount,
}) {
  const [propPrompt, setPropPrompt] = useState("red paper lantern,japanese lantern");
  const [heroes, setHeroes] = useState(2);

  if (!effects) return null;
  const sky = effects.sky || {};
  const lights = Array.isArray(effects.lights) ? effects.lights : [];
  const water = effects.water || {};
  const mist = effects.mist || {};
  const busy = Boolean(busyTask);

  const patchSky = (p) => onChangeEffects({ ...effects, sky: { ...sky, ...p } });
  const patchWater = (p) =>
    onChangeEffects({ ...effects, water: { ...water, ...p } });
  const patchMist = (p) =>
    onChangeEffects({ ...effects, mist: { ...mist, ...p } });
  const patchLight = (id, p) =>
    onChangeEffects({
      ...effects,
      lights: lights.map((l) => (l.id === id ? { ...l, ...p } : l)),
    });
  const deleteLight = (id) =>
    onChangeEffects({ ...effects, lights: lights.filter((l) => l.id !== id) });

  return (
    <div className="flex flex-1 flex-col gap-3 overflow-y-auto px-3 pt-2 pb-4 text-[11px]">
      {/* Playback & Looping MP4 */}
      <div className="flex flex-col gap-2 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-elevated)] p-2.5">
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={onTogglePlay}
            className="flex h-7 flex-1 items-center justify-center gap-1.5 rounded border border-[var(--studio-border)] bg-[var(--studio-bg)] font-medium hover:border-[var(--accent-border)]"
          >
            {playing ? <Pause className="size-3" /> : <Play className="size-3" />}
            {playing ? "Pause" : "Play"}
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={onSaveEffects}
            title="Save effects.json"
            className="flex h-7 items-center gap-1 rounded border border-[var(--studio-border)] bg-[var(--studio-bg)] px-2 hover:border-[var(--accent-border)] disabled:opacity-45"
          >
            <Save className="size-3" />
            Save
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={onExportLoopMp4}
            title="Export seamless looping MP4"
            className="flex h-7 items-center gap-1 rounded bg-[var(--accent)] px-2 font-semibold text-black disabled:opacity-45"
          >
            <Video className="size-3" />
            MP4
          </button>
        </div>
        <div className="flex items-center justify-between gap-2">
          <span className="text-[var(--studio-muted)]">Loop duration</span>
          <div className="flex gap-1">
            {[4, 6, 8].map((sec) => (
              <button
                key={sec}
                type="button"
                data-active={Math.round(effects.loop_duration_s || 4) === sec}
                onClick={() => onChangeEffects({ ...effects, loop_duration_s: sec })}
                className="seg-btn h-5 rounded border border-[var(--studio-border)] px-2 text-[10px]"
              >
                {sec}s
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Sky Fill */}
      <div className="flex flex-col gap-2 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-elevated)] p-2.5">
        <div className="flex items-center justify-between">
          <span className="flex items-center gap-1.5 font-semibold text-[var(--studio-text)]">
            <Cloud className="size-3.5 text-[var(--accent)]" />
            Sky Dome Fill
          </span>
          <Switch
            checked={Boolean(sky.enabled)}
            onCheckedChange={(v) => patchSky({ enabled: v })}
          />
        </div>
        <button
          type="button"
          disabled={busy}
          onClick={onAutoSky}
          className="flex h-7 w-full items-center justify-center gap-1.5 rounded border border-[var(--studio-border-strong)] bg-[var(--studio-bg)] font-medium disabled:opacity-45"
        >
          {busyTask === "sky" && <Loader2 className="size-3 animate-spin" />}
          Auto-Fill Sky (LaMa + SAM 3)
        </button>
        {sky.enabled && (
          <>
            <label className="flex flex-col gap-1">
              <span className="flex justify-between text-[var(--studio-muted)]">
                <span>Horizon Blend</span>
                <span className="font-mono-num">{Number(sky.horizon_blend ?? 0.25).toFixed(2)}</span>
              </span>
              <Slider
                min={0}
                max={100}
                step={5}
                value={[Math.round((sky.horizon_blend ?? 0.25) * 100)]}
                onValueChange={([v]) => patchSky({ horizon_blend: v / 100 })}
              />
            </label>
            <div className="flex items-center justify-between">
              <span className="text-[var(--studio-muted)]">Clip near-sky splats</span>
              <Switch
                checked={Boolean(sky.clip_enabled)}
                onCheckedChange={(v) => patchSky({ clip_enabled: v })}
              />
            </div>
            {sky.clip_enabled && (
              <label className="flex flex-col gap-1">
                <span className="flex justify-between text-[var(--studio-muted)]">
                  <span>Clip depth</span>
                  <span className="font-mono-num">{Math.round(sky.clip_depth_m ?? 120)}m</span>
                </span>
                <Slider
                  min={20}
                  max={400}
                  step={5}
                  value={[Math.round(sky.clip_depth_m ?? 120)]}
                  onValueChange={([v]) => patchSky({ clip_depth_m: v })}
                />
              </label>
            )}
          </>
        )}
      </div>

      {/* Lights */}
      <div className="flex flex-col gap-2 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-elevated)] p-2.5">
        <div className="flex items-center justify-between">
          <span className="flex items-center gap-1.5 font-semibold text-[var(--studio-text)]">
            <Flame className="size-3.5 text-[var(--accent)]" />
            Light Emitters ({lights.length})
          </span>
        </div>
        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            disabled={busy}
            onClick={onAutoLights}
            className="flex h-7 items-center justify-center gap-1 rounded border border-[var(--studio-border-strong)] bg-[var(--studio-bg)] font-medium disabled:opacity-45"
          >
            {busyTask === "lights" && <Loader2 className="size-3 animate-spin" />}
            Auto-Detect
          </button>
          <button
            type="button"
            data-active={placingLight}
            onClick={onTogglePlaceLight}
            className="seg-btn flex h-7 items-center justify-center gap-1 rounded border border-[var(--studio-border-strong)] bg-[var(--studio-bg)] font-medium"
          >
            <Plus className="size-3" />
            {placingLight ? "Click 3D…" : "Place Light"}
          </button>
        </div>

        <div className="flex max-h-48 flex-col gap-1 overflow-y-auto pr-0.5">
          {lights.map((light) => {
            const sel = selectedLightId === light.id;
            return (
              <div
                key={light.id}
                onClick={() => onSelectLight(light.id)}
                data-selected={sel}
                className="flex cursor-pointer flex-col gap-1.5 rounded border border-[var(--studio-border)] bg-[var(--studio-bg)] p-1.5 data-[selected=true]:border-[var(--accent-border)]"
              >
                <div className="flex items-center justify-between gap-1.5">
                  <div className="flex min-w-0 items-center gap-1.5">
                    <input
                      type="color"
                      value={rgbToHex(light.color_rgb)}
                      onClick={(e) => e.stopPropagation()}
                      onChange={(e) =>
                        patchLight(light.id, { color_rgb: hexToRgb(e.target.value) })
                      }
                      className="h-4 w-4 cursor-pointer rounded border-0 bg-transparent p-0"
                    />
                    <span className="truncate font-mono-num text-[10.5px] font-medium">
                      {light.id}
                    </span>
                  </div>
                  <div className="flex items-center gap-1">
                    <Switch
                      checked={light.enabled !== false}
                      onCheckedChange={(v) => patchLight(light.id, { enabled: v })}
                    />
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        deleteLight(light.id);
                      }}
                      className="text-[var(--studio-muted)] hover:text-red-400"
                    >
                      <Trash2 className="size-3" />
                    </button>
                  </div>
                </div>
                {sel && (
                  <div
                    className="flex flex-col gap-1.5 border-t border-[var(--studio-border)] pt-1.5"
                    onClick={(e) => e.stopPropagation()}
                  >
                    <select
                      value={light.preset}
                      onChange={(e) => patchLight(light.id, { preset: e.target.value })}
                      className="h-6 rounded border border-[var(--studio-border)] bg-[var(--studio-elevated)] px-1.5 text-[10.5px]"
                    >
                      {LIGHT_PRESETS.map((p) => (
                        <option key={p} value={p}>
                          {p}
                        </option>
                      ))}
                    </select>
                    <label className="flex flex-col gap-0.5">
                      <span className="flex justify-between text-[10px] text-[var(--studio-muted)]">
                        <span>Intensity</span>
                        <span className="font-mono-num">{Number(light.intensity ?? 1).toFixed(2)}</span>
                      </span>
                      <Slider
                        min={10}
                        max={300}
                        step={5}
                        value={[Math.round((light.intensity ?? 1) * 100)]}
                        onValueChange={([v]) => patchLight(light.id, { intensity: v / 100 })}
                      />
                    </label>
                    <label className="flex flex-col gap-0.5">
                      <span className="flex justify-between text-[10px] text-[var(--studio-muted)]">
                        <span>Radius (m)</span>
                        <span className="font-mono-num">{Number(light.radius_m ?? 0.8).toFixed(2)}</span>
                      </span>
                      <Slider
                        min={20}
                        max={600}
                        step={10}
                        value={[Math.round((light.radius_m ?? 0.8) * 100)]}
                        onValueChange={([v]) => patchLight(light.id, { radius_m: v / 100 })}
                      />
                    </label>
                    <div className="flex items-center justify-between text-[10px]">
                      <span className="text-[var(--studio-muted)]">Volumetric cone</span>
                      <Switch
                        checked={Boolean(light.cone)}
                        onCheckedChange={(v) => patchLight(light.id, { cone: v })}
                      />
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* 3D Props / Japanese Red Lanterns */}
      <div className="flex flex-col gap-2 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-elevated)] p-2.5">
        <div className="flex items-center justify-between">
          <span className="flex items-center gap-1.5 font-semibold text-[var(--studio-text)]">
            <Lamp className="size-3.5 text-[var(--accent)]" />
            3D Props ({instanceCount || 0})
          </span>
        </div>
        <input
          type="text"
          value={propPrompt}
          onChange={(e) => setPropPrompt(e.target.value)}
          placeholder="red paper lantern,japanese lantern"
          className="h-7 rounded border border-[var(--studio-border)] bg-[var(--studio-bg)] px-2 text-[10.5px]"
        />
        <div className="flex items-center justify-between gap-2 text-[10.5px]">
          <span className="text-[var(--studio-muted)]">Hero SAM 3D models</span>
          <div className="flex gap-1">
            {[1, 2, 3].map((n) => (
              <button
                key={n}
                type="button"
                data-active={heroes === n}
                onClick={() => setHeroes(n)}
                className="seg-btn h-5 w-6 rounded border border-[var(--studio-border)] text-[10px]"
              >
                {n}
              </button>
            ))}
          </div>
        </div>
        <button
          type="button"
          disabled={busy}
          onClick={() => onExtractProps(propPrompt, heroes)}
          className="flex h-7 w-full items-center justify-center gap-1.5 rounded border border-[var(--studio-border-strong)] bg-[var(--studio-bg)] font-medium disabled:opacity-45"
        >
          {busyTask === "props" && <Loader2 className="size-3 animate-spin" />}
          Extract Hero + Instanced GLBs
        </button>
        <label className="flex flex-col gap-0.5">
          <span className="flex justify-between text-[10px] text-[var(--studio-muted)]">
            <span>Wind Sway</span>
            <span className="font-mono-num">{Number(effects.wind_sway ?? 1).toFixed(2)}×</span>
          </span>
          <Slider
            min={0}
            max={250}
            step={5}
            value={[Math.round((effects.wind_sway ?? 1) * 100)]}
            onValueChange={([v]) => onChangeEffects({ ...effects, wind_sway: v / 100 })}
          />
        </label>
      </div>

      {/* Water & Mist */}
      <div className="flex flex-col gap-2 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-elevated)] p-2.5">
        <div className="flex items-center justify-between">
          <span className="flex items-center gap-1.5 font-semibold text-[var(--studio-text)]">
            <Droplets className="size-3.5 text-[var(--accent)]" />
            Water &amp; Mist
          </span>
          <Switch
            checked={Boolean(water.enabled)}
            onCheckedChange={(v) => patchWater({ enabled: v })}
          />
        </div>
        <div className="grid grid-cols-2 gap-1.5">
          <button
            type="button"
            disabled={busy}
            onClick={onAutoWater}
            className="flex h-7 items-center justify-center gap-1 rounded border border-[var(--studio-border-strong)] bg-[var(--studio-bg)] font-medium disabled:opacity-45"
          >
            {busyTask === "water" && <Loader2 className="size-3 animate-spin" />}
            Auto-Detect
          </button>
          <button
            type="button"
            onClick={onOpenFlowBrush}
            className="flex h-7 items-center justify-center gap-1 rounded border border-[var(--accent-border)] bg-[var(--accent-soft)] font-medium text-[var(--accent)]"
          >
            Flow Brush
          </button>
        </div>
        <button
          type="button"
          disabled={!aiAvailable || busy}
          onClick={onAiWaterFlow}
          className="flex h-7 w-full items-center justify-center gap-1.5 rounded border border-[var(--studio-border-strong)] bg-[var(--studio-bg)] font-medium disabled:opacity-45"
        >
          {busyTask === "ai_flow" && <Loader2 className="size-3 animate-spin" />}
          AI Flow (LTX-Video + RAFT)
        </button>

        {water.enabled && (
          <>
            <select
              value={water.preset || "rippling_river"}
              onChange={(e) => patchWater({ preset: e.target.value })}
              className="h-6 rounded border border-[var(--studio-border)] bg-[var(--studio-bg)] px-1.5 text-[10.5px]"
            >
              <option value="calm_lake">Calm Lake (mirror ripples)</option>
              <option value="rippling_river">Rippling River</option>
              <option value="waterfall_cascade">Waterfall Cascade (dual-phase)</option>
            </select>
            <label className="flex flex-col gap-0.5">
              <span className="flex justify-between text-[10px] text-[var(--studio-muted)]">
                <span>Flow Amplitude</span>
                <span className="font-mono-num">{Number(water.amplitude ?? 0.5).toFixed(2)}</span>
              </span>
              <Slider
                min={0}
                max={100}
                step={5}
                value={[Math.round((water.amplitude ?? 0.5) * 100)]}
                onValueChange={([v]) => patchWater({ amplitude: v / 100 })}
              />
            </label>
            <label className="flex flex-col gap-0.5">
              <span className="flex justify-between text-[10px] text-[var(--studio-muted)]">
                <span>Shimmer / Foam</span>
                <span className="font-mono-num">{Number(water.shimmer ?? 0.35).toFixed(2)}</span>
              </span>
              <Slider
                min={0}
                max={100}
                step={5}
                value={[Math.round((water.shimmer ?? 0.35) * 100)]}
                onValueChange={([v]) => patchWater({ shimmer: v / 100 })}
              />
            </label>
          </>
        )}

        <div className="flex items-center justify-between border-t border-[var(--studio-border)] pt-1.5">
          <span className="text-[var(--studio-muted)]">Drifting lake mist</span>
          <Switch
            checked={Boolean(mist.enabled)}
            onCheckedChange={(v) => patchMist({ enabled: v })}
          />
        </div>
        {mist.enabled && (
          <label className="flex flex-col gap-0.5">
            <span className="flex justify-between text-[10px] text-[var(--studio-muted)]">
              <span>Mist Density</span>
              <span className="font-mono-num">{Number(mist.density ?? 0.35).toFixed(2)}</span>
            </span>
            <Slider
              min={5}
              max={90}
              step={5}
              value={[Math.round((mist.density ?? 0.35) * 100)]}
              onValueChange={([v]) => patchMist({ density: v / 100 })}
            />
          </label>
        )}
      </div>
    </div>
  );
}
