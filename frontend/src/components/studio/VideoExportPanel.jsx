import {
  ArrowDown,
  ArrowUp,
  Camera,
  Eye,
  EyeOff,
  Loader2,
  Play,
  Plus,
  RefreshCw,
  Square,
  Trash2,
  Video,
  X,
} from "lucide-react";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import {
  CAMERA_PRESETS,
  DEFAULT_CAMERA_MOTION,
  PATH_LOOP_MODES,
  normalizeCameraMotion,
  resolveMotionTimeline,
} from "@/engines/cameraPath";

const DURATIONS = [4, 6, 8, 10, 12];
const RESOLUTIONS = [
  { value: 1920, label: "1080p" },
  { value: 2560, label: "1440p" },
  { value: 3840, label: "4K" },
];
const FPS_OPTIONS = [24, 30, 60];

export default function VideoExportPanel({
  effects,
  videoExport,
  hasHybrid,
  hasScene,
  hasPhoto = false,
  ffmpegAvailable,
  onChangeCameraMotion,
  onAddKeyframe,
  onInsertHomeKeyframe,
  onUpdateKeyframe,
  onJumpKeyframe,
  onDeleteKeyframe,
  onMoveKeyframe,
  onClearKeyframes,
  onToggleCameraPreview,
  onSetShowPathOverlay,
  onSetVideoExportOption,
  onExportVideo,
  onCancelExport,
}) {
  const cameraMotion = normalizeCameraMotion(
    effects?.camera_motion || DEFAULT_CAMERA_MOTION,
  );
  const keyframes = cameraMotion.keyframes;
  const overlay = cameraMotion.overlay_transition;
  const motionDur = Math.round(videoExport?.durationSec || 6);
  const timeline = resolveMotionTimeline(motionDur, cameraMotion);
  const hasHolds = timeline.startHoldSec > 0 || timeline.endHoldSec > 0;
  const totalLabel = `${timeline.totalDurationSec.toFixed(1).replace(/\.0$/, "")}s`;
  const kf0Dist =
    keyframes.length > 0
      ? Math.hypot(...keyframes[0].position)
      : Number.POSITIVE_INFINITY;
  const showInsertHomeHelper =
    overlay.enabled &&
    hasPhoto &&
    cameraMotion.mode === "custom_path" &&
    (keyframes.length === 0 || kf0Dist > 0.15);
  const patchOverlay = (patch) =>
    onChangeCameraMotion({ overlay_transition: { ...overlay, ...patch } });
  const activePreset =
    CAMERA_PRESETS.find((p) => p.id === cameraMotion.preset) || CAMERA_PRESETS[0];
  const busy = Boolean(videoExport?.exporting);
  const canSwitchSource = Boolean(hasHybrid && hasScene);
  const effectiveSource =
    videoExport?.source === "scene" && hasScene
      ? "scene"
      : hasHybrid
        ? "hybrid"
        : "scene";
  const pct = Math.round((videoExport?.progress || 0) * 100);
  const statusText =
    videoExport?.phase === "encoding"
      ? `Encoding MP4…`
      : videoExport?.totalFrames > 0
        ? `Frame ${videoExport.frame}/${videoExport.totalFrames} · ${videoExport.width}×${videoExport.height}`
        : `Exporting ${pct}%`;

  return (
    <div className="flex flex-col gap-2.5">
      {/* Camera Motion */}
      <div className="flex flex-col gap-2 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-elevated)] p-2.5">
        <div className="flex items-center justify-between">
          <span className="flex items-center gap-1.5 font-semibold text-[var(--studio-text)]">
            <Camera className="size-3.5 text-[var(--accent)]" />
            Camera Motion
          </span>
          <button
            type="button"
            data-active={Boolean(videoExport?.previewingCamera)}
            onClick={onToggleCameraPreview}
            className="seg-btn flex h-5 items-center gap-1 rounded border border-[var(--studio-border)] bg-[var(--studio-bg)] px-1.5 text-[10px]"
          >
            {videoExport?.previewingCamera ? (
              <>
                <Square className="size-2.5" /> Stop
              </>
            ) : (
              <>
                <Play className="size-2.5" /> Preview
              </>
            )}
          </button>
        </div>

        <div className="seg-track grid w-full grid-cols-2">
          <button
            type="button"
            className="seg-btn h-6 text-[10.5px]"
            data-active={cameraMotion.mode === "preset"}
            onClick={() => onChangeCameraMotion({ mode: "preset" })}
          >
            Auto Preset
          </button>
          <button
            type="button"
            className="seg-btn h-6 text-[10.5px]"
            data-active={cameraMotion.mode === "custom_path"}
            onClick={() => onChangeCameraMotion({ mode: "custom_path" })}
          >
            Custom Path ({keyframes.length})
          </button>
        </div>

        {cameraMotion.mode === "preset" ? (
          <div className="flex flex-col gap-2">
            <select
              value={cameraMotion.preset}
              aria-label="Camera motion preset"
              onChange={(e) => onChangeCameraMotion({ preset: e.target.value })}
              className="h-7 rounded border border-[var(--studio-border)] bg-[var(--studio-bg)] px-2 text-[10.5px]"
            >
              {CAMERA_PRESETS.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label}
                </option>
              ))}
            </select>
            <p className="text-[10px] leading-snug text-[var(--studio-muted)]">
              {activePreset.description}
            </p>
            {cameraMotion.preset !== "living_still" && (
              <label className="flex flex-col gap-1">
                <span className="flex justify-between text-[10px] text-[var(--studio-muted)]">
                  <span>Motion Intensity</span>
                  <span className="font-mono-num">
                    {Math.round(cameraMotion.intensity * 100)}%
                  </span>
                </span>
                <Slider
                  min={0}
                  max={100}
                  step={5}
                  value={[Math.round(cameraMotion.intensity * 100)]}
                  onValueChange={([v]) =>
                    onChangeCameraMotion({ intensity: v / 100 })
                  }
                />
              </label>
            )}
          </div>
        ) : (
          <div className="flex flex-col gap-2">
            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={onAddKeyframe}
                className="flex h-7 flex-1 items-center justify-center gap-1 rounded border border-[var(--accent-border)] bg-[var(--accent-soft)] font-medium text-[var(--accent)] hover:opacity-90"
              >
                <Plus className="size-3" />
                Add Keyframe
              </button>
              <button
                type="button"
                title={
                  videoExport?.showPathOverlay
                    ? "Hide 3D path overlay"
                    : "Show 3D path overlay"
                }
                onClick={() =>
                  onSetShowPathOverlay(!videoExport?.showPathOverlay)
                }
                className="flex size-7 items-center justify-center rounded border border-[var(--studio-border)] bg-[var(--studio-bg)] text-[var(--studio-muted)] hover:text-[var(--studio-text)]"
              >
                {videoExport?.showPathOverlay ? (
                  <Eye className="size-3.5" />
                ) : (
                  <EyeOff className="size-3.5" />
                )}
              </button>
              {keyframes.length > 0 && (
                <button
                  type="button"
                  title="Clear all keyframes"
                  onClick={onClearKeyframes}
                  className="flex size-7 items-center justify-center rounded border border-[var(--studio-border)] bg-[var(--studio-bg)] text-[var(--studio-muted)] hover:text-red-400"
                >
                  <Trash2 className="size-3.5" />
                </button>
              )}
            </div>

            <div className="seg-track grid w-full grid-cols-3">
              {PATH_LOOP_MODES.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  className="seg-btn h-5 px-1 text-[9.5px]"
                  data-active={cameraMotion.loop_mode === m.id}
                  onClick={() => onChangeCameraMotion({ loop_mode: m.id })}
                >
                  {m.label}
                </button>
              ))}
            </div>

            <label className="flex flex-col gap-1">
              <span className="flex justify-between text-[10px] text-[var(--studio-muted)]">
                <span>Path Smoothness</span>
                <span className="font-mono-num">
                  {Math.round(cameraMotion.smoothness * 100)}%
                </span>
              </span>
              <Slider
                min={0}
                max={100}
                step={5}
                value={[Math.round(cameraMotion.smoothness * 100)]}
                onValueChange={([v]) =>
                  onChangeCameraMotion({ smoothness: v / 100 })
                }
                aria-label="Custom camera path smoothness"
              />
            </label>

            {keyframes.length < 2 ? (
              <p className="rounded border border-dashed border-[var(--studio-border)] bg-[var(--studio-bg)] p-2 text-[10px] leading-snug text-[var(--studio-muted)]">
                Move the camera in 3D and click{" "}
                <strong className="text-[var(--studio-text)]">
                  + Add Keyframe
                </strong>{" "}
                to build a smooth constant-speed spline path.
              </p>
            ) : null}

            {keyframes.length > 0 && (
              <div className="flex max-h-36 flex-col gap-1 overflow-y-auto pr-0.5">
                {keyframes.map((kf, idx) => (
                  <div
                    key={kf.id}
                    onClick={() => onJumpKeyframe(kf.id)}
                    className="flex cursor-pointer items-center justify-between gap-1 rounded border border-[var(--studio-border)] bg-[var(--studio-bg)] px-2 py-1 hover:border-[var(--accent-border)]"
                  >
                    <span className="font-mono-num text-[10.5px] font-medium">
                      #{idx + 1}{" "}
                      <span className="text-[var(--studio-muted)]">
                        fov {Math.round(kf.fov)}°
                      </span>
                    </span>
                    <div
                      className="flex items-center gap-0.5"
                      onClick={(e) => e.stopPropagation()}
                    >
                      <button
                        type="button"
                        title="Overwrite with current view"
                        onClick={() => onUpdateKeyframe(kf.id)}
                        className="rounded p-0.5 text-[var(--studio-muted)] hover:text-[var(--accent)]"
                      >
                        <RefreshCw className="size-3" />
                      </button>
                      <button
                        type="button"
                        title="Move earlier"
                        disabled={idx === 0}
                        onClick={() => onMoveKeyframe(kf.id, -1)}
                        className="rounded p-0.5 text-[var(--studio-muted)] hover:text-[var(--studio-text)] disabled:opacity-30"
                      >
                        <ArrowUp className="size-3" />
                      </button>
                      <button
                        type="button"
                        title="Move later"
                        disabled={idx === keyframes.length - 1}
                        onClick={() => onMoveKeyframe(kf.id, 1)}
                        className="rounded p-0.5 text-[var(--studio-muted)] hover:text-[var(--studio-text)] disabled:opacity-30"
                      >
                        <ArrowDown className="size-3" />
                      </button>
                      <button
                        type="button"
                        title="Delete keyframe"
                        onClick={() => onDeleteKeyframe(kf.id)}
                        className="rounded p-0.5 text-[var(--studio-muted)] hover:text-red-400"
                      >
                        <Trash2 className="size-3" />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* Start & End Hold (additive) */}
        <div className="grid grid-cols-2 gap-2 border-t border-[var(--studio-border)] pt-2">
          <label className="flex flex-col gap-1">
            <span className="flex justify-between text-[10px] text-[var(--studio-muted)]">
              <span>Start Hold</span>
              <span className="font-mono-num">
                {cameraMotion.start_hold_s.toFixed(1)}s
              </span>
            </span>
            <Slider
              min={0}
              max={50}
              step={1}
              value={[Math.round(cameraMotion.start_hold_s * 10)]}
              onValueChange={([v]) =>
                onChangeCameraMotion({ start_hold_s: v / 10 })
              }
              aria-label="Camera start hold seconds"
            />
          </label>
          <label className="flex flex-col gap-1">
            <span className="flex justify-between text-[10px] text-[var(--studio-muted)]">
              <span>End Hold</span>
              <span className="font-mono-num">
                {cameraMotion.end_hold_s.toFixed(1)}s
              </span>
            </span>
            <Slider
              min={0}
              max={50}
              step={1}
              value={[Math.round(cameraMotion.end_hold_s * 10)]}
              onValueChange={([v]) =>
                onChangeCameraMotion({ end_hold_s: v / 10 })
              }
              aria-label="Camera end hold seconds"
            />
          </label>
        </div>
      </div>

      {/* Video Export Settings */}
      <div className="flex flex-col gap-2 rounded-lg border border-[var(--studio-border)] bg-[var(--studio-elevated)] p-2.5">
        <span className="flex items-center gap-1.5 font-semibold text-[var(--studio-text)]">
          <Video className="size-3.5 text-[var(--accent)]" />
          Video Export (MP4)
        </span>

        {canSwitchSource && (
          <div className="flex items-center justify-between gap-2">
            <span className="text-[var(--studio-muted)]">Source</span>
            <div className="seg-track grid grid-cols-2">
              <button
                type="button"
                className="seg-btn h-5 px-2 text-[10px]"
                data-active={effectiveSource === "hybrid"}
                onClick={() => onSetVideoExportOption("source", "hybrid")}
              >
                Hybrid 3D
              </button>
              <button
                type="button"
                className="seg-btn h-5 px-2 text-[10px]"
                data-active={effectiveSource === "scene"}
                onClick={() => onSetVideoExportOption("source", "scene")}
              >
                3D Splat
              </button>
            </div>
          </div>
        )}

        <div className="flex items-center justify-between gap-2">
          <span className="flex items-center gap-1.5 text-[var(--studio-muted)]">
            <span>Motion</span>
            {hasHolds && (
              <span className="font-mono-num rounded bg-[var(--accent-soft)] px-1 py-0.5 text-[9.5px] font-medium text-[var(--accent)]">
                Total {totalLabel}
              </span>
            )}
          </span>
          <div className="flex gap-1">
            {DURATIONS.map((sec) => (
              <button
                key={sec}
                type="button"
                data-active={motionDur === sec}
                onClick={() => onSetVideoExportOption("durationSec", sec)}
                className="seg-btn h-5 rounded border border-[var(--studio-border)] px-1.5 text-[10px]"
              >
                {sec}s
              </button>
            ))}
          </div>
        </div>

        {/* Photo Overlay Transition */}
        <div className="flex flex-col gap-2 border-t border-[var(--studio-border)] pt-2">
          <div
            className="flex items-center justify-between gap-2"
            title={
              hasPhoto
                ? "Start video on aligned source photo and fade smoothly into the 3D scene"
                : "Requires a source photo"
            }
          >
            <label
              htmlFor="video-overlay-fade"
              className={`text-[10.5px] ${
                hasPhoto ? "text-[var(--studio-text)]" : "text-[var(--studio-muted)]"
              }`}
            >
              Photo → Scene Fade
            </label>
            <Switch
              id="video-overlay-fade"
              disabled={!hasPhoto}
              checked={Boolean(overlay.enabled && hasPhoto)}
              onCheckedChange={(v) => patchOverlay({ enabled: v })}
            />
          </div>

          {overlay.enabled && hasPhoto && (
            <div className="flex flex-col gap-2 pl-0.5">
              <label className="flex flex-col gap-1">
                <span className="flex justify-between text-[10px] text-[var(--studio-muted)]">
                  <span>Intro Fade</span>
                  <span className="font-mono-num">
                    {overlay.intro_s.toFixed(1)}s
                  </span>
                </span>
                <Slider
                  min={2}
                  max={40}
                  step={1}
                  value={[Math.round(overlay.intro_s * 10)]}
                  onValueChange={([v]) => patchOverlay({ intro_s: v / 10 })}
                  aria-label="Intro photo fade duration seconds"
                />
              </label>

              <div className="flex items-center justify-between gap-2">
                <label
                  htmlFor="video-overlay-outro"
                  className="text-[10px] text-[var(--studio-muted)]"
                >
                  Outro Fade to Photo
                </label>
                <Switch
                  id="video-overlay-outro"
                  checked={Boolean(overlay.outro_enabled)}
                  onCheckedChange={(v) => patchOverlay({ outro_enabled: v })}
                />
              </div>

              {overlay.outro_enabled && (
                <label className="flex flex-col gap-1">
                  <span className="flex justify-between text-[10px] text-[var(--studio-muted)]">
                    <span>Outro Fade</span>
                    <span className="font-mono-num">
                      {overlay.outro_s.toFixed(1)}s
                    </span>
                  </span>
                  <Slider
                    min={2}
                    max={40}
                    step={1}
                    value={[Math.round(overlay.outro_s * 10)]}
                    onValueChange={([v]) => patchOverlay({ outro_s: v / 10 })}
                    aria-label="Outro photo fade duration seconds"
                  />
                </label>
              )}

              {showInsertHomeHelper && onInsertHomeKeyframe && (
                <div className="flex items-center justify-between gap-2 rounded border border-[var(--accent-border)] bg-[var(--accent-soft)] px-2 py-1.5 text-[10px]">
                  <span className="text-[var(--studio-muted)]">
                    Align #1 to photo
                  </span>
                  <button
                    type="button"
                    onClick={onInsertHomeKeyframe}
                    className="rounded bg-[var(--accent)] px-1.5 py-0.5 font-medium text-[var(--accent-fg)] hover:opacity-90"
                  >
                    Insert Home as #1
                  </button>
                </div>
              )}
            </div>
          )}
        </div>

        <div className="flex items-center justify-between gap-2">
          <span className="text-[var(--studio-muted)]">Resolution</span>
          <div className="seg-track grid grid-cols-3">
            {RESOLUTIONS.map((r) => (
              <button
                key={r.value}
                type="button"
                className="seg-btn h-5 px-2 text-[10px]"
                data-active={(videoExport?.resolution || 1920) === r.value}
                onClick={() => onSetVideoExportOption("resolution", r.value)}
              >
                {r.label}
              </button>
            ))}
          </div>
        </div>

        <div className="flex items-center justify-between gap-2">
          <span className="text-[var(--studio-muted)]">FPS</span>
          <div className="seg-track grid grid-cols-3">
            {FPS_OPTIONS.map((f) => (
              <button
                key={f}
                type="button"
                className="seg-btn h-5 px-2.5 text-[10px]"
                data-active={(videoExport?.fps || 30) === f}
                onClick={() => onSetVideoExportOption("fps", f)}
              >
                {f}
              </button>
            ))}
          </div>
        </div>

        <div className="flex items-center justify-between gap-2">
          <span className="text-[var(--studio-muted)]">Quality</span>
          <div className="seg-track grid grid-cols-2">
            <button
              type="button"
              className="seg-btn h-5 px-2 text-[10px]"
              data-active={(videoExport?.quality || "high") === "high"}
              onClick={() => onSetVideoExportOption("quality", "high")}
            >
              High
            </button>
            <button
              type="button"
              disabled={!ffmpegAvailable}
              title={
                ffmpegAvailable
                  ? "Server FFmpeg libx264 CRF 14 (lossless PNG frames)"
                  : "Install FFmpeg on PATH to enable Ultra CRF 14 encoding"
              }
              className="seg-btn h-5 px-2 text-[10px] disabled:opacity-40"
              data-active={videoExport?.quality === "ultra"}
              onClick={() => onSetVideoExportOption("quality", "ultra")}
            >
              Ultra
            </button>
          </div>
        </div>

        {busy ? (
          <div className="flex flex-col gap-1.5">
            <div className="flex items-center justify-between text-[10px] text-[var(--studio-muted)]">
              <span className="flex items-center gap-1.5 font-mono-num">
                <Loader2 className="size-3 animate-spin text-[var(--accent)]" />
                {statusText}
              </span>
              <button
                type="button"
                onClick={onCancelExport}
                className="flex items-center gap-0.5 rounded border border-[var(--studio-border)] px-1.5 py-0.5 text-[9.5px] text-[var(--studio-text)] hover:border-red-400 hover:text-red-400"
              >
                <X className="size-2.5" /> Cancel
              </button>
            </div>
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--studio-bg)]">
              <div
                className="h-full bg-[var(--accent)] transition-all duration-150"
                style={{ width: `${Math.max(4, pct)}%` }}
              />
            </div>
          </div>
        ) : (
          <button
            type="button"
            onClick={onExportVideo}
            className="flex h-7 w-full items-center justify-center gap-1.5 rounded bg-[var(--accent)] font-semibold text-[var(--accent-fg)] hover:opacity-90"
          >
            <Video className="size-3.5" />
            Export {effectiveSource === "hybrid" ? "Hybrid " : ""}MP4
          </button>
        )}
      </div>
    </div>
  );
}
