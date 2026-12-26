import { ArrayBufferTarget, Muxer } from "mp4-muxer";
import type { DirectorHost, FinaleDurations } from "../types/state";
import {
  evaluateFinaleState,
  getTotalFinaleDuration,
  type FinaleEvalContext,
} from "./FinaleTimeline";

export interface FinaleExportOptions {
  placeId: string;
  startPhotoId: string;
  durations: FinaleDurations;
  width: number;
  height: number;
  fps: 24 | 30 | 60;
  bitrateMbps: number;
  showPlacePillOnGlobe: boolean;
  bridgeFromBlack?: boolean;
  showArcs?: boolean;
  onCaptureVisibilityChange?: (capturing: boolean) => void;
}

export interface ExportProgress {
  phase: "preparing" | "encoding" | "finalizing";
  frameIndex: number;
  totalFrames: number;
  timeSec: number;
  fraction: number;
  codecLabel: string;
}

export interface ExportResult {
  blob: Blob;
  filename: string;
  codecLabel: string;
  usedFallback: boolean;
}

const H264_CODEC = "avc1.640028";
const H264_LABEL = "H.264 High Profile (avc1.640028) · MP4";
const ENCODE_QUEUE_LIMIT = 4;
const WEBM_MIME_CANDIDATES = [
  "video/webm;codecs=vp9",
  "video/webm;codecs=vp8",
  "video/webm",
] as const;

function toEvenDim(value: number): number {
  const safe = Number.isFinite(value) ? Math.max(2, Math.round(value)) : 2;
  return Math.max(2, safe - (safe % 2));
}

function throwIfAborted(signal: AbortSignal): void {
  if (signal.aborted) {
    throw new DOMException("Export cancelled.", "AbortError");
  }
}

function sleepMs(ms: number): Promise<void> {
  return new Promise((resolve) => {
    window.setTimeout(resolve, ms);
  });
}

function sanitizeFilenameSegment(raw: string): string {
  return raw.toLowerCase().replace(/[^a-z0-9_-]+/g, "-").replace(/^-+|-+$/g, "") || "globe";
}

function pickSupportedWebmMime(): string {
  if (typeof MediaRecorder === "undefined") {
    return "";
  }
  for (const candidate of WEBM_MIME_CANDIDATES) {
    if (
      typeof MediaRecorder.isTypeSupported !== "function" ||
      MediaRecorder.isTypeSupported(candidate)
    ) {
      return candidate;
    }
  }
  return "";
}

/**
 * Checks whether the current browser supports WebCodecs H.264 High Profile
 * (`avc1.640028`) encoding for the requested output dimensions and rate.
 */
export async function isWebCodecsH264Supported(
  width: number,
  height: number,
  fps: number,
  bitrateBps: number,
): Promise<boolean> {
  if (
    typeof VideoEncoder === "undefined" ||
    typeof VideoFrame === "undefined" ||
    typeof VideoEncoder.isConfigSupported !== "function"
  ) {
    return false;
  }

  try {
    const support = await VideoEncoder.isConfigSupported({
      codec: H264_CODEC,
      width: toEvenDim(width),
      height: toEvenDim(height),
      bitrate: Math.max(500_000, Math.round(bitrateBps)),
      framerate: fps,
      avc: { format: "avc" },
    });
    return support.supported === true;
  } catch {
    return false;
  }
}

function buildEvalContext(
  app: DirectorHost,
  opts: FinaleExportOptions,
): FinaleEvalContext {
  const place = app.getManifest().places.find((p) => p.id === opts.placeId);
  return {
    placeId: opts.placeId,
    photoId: opts.startPhotoId,
    targetLatDeg: place?.lat ?? 0,
    targetLonDeg: place?.lon ?? 0,
    bridgeFromBlack: opts.bridgeFromBlack ?? true,
    showArcs: opts.showArcs ?? true,
    showPlacePillOnGlobe: opts.showPlacePillOnGlobe,
  };
}

async function encodeWithWebCodecsMp4(
  app: DirectorHost,
  opts: FinaleExportOptions,
  evalContext: FinaleEvalContext,
  width: number,
  height: number,
  totalFrames: number,
  bitrateBps: number,
  onProgress: (progress: ExportProgress) => void,
  signal: AbortSignal,
): Promise<ExportResult> {
  const canvas = app.getCanvas();
  const target = new ArrayBufferTarget();
  const muxer = new Muxer({
    target,
    video: {
      codec: "avc",
      width,
      height,
      frameRate: opts.fps,
    },
    fastStart: "in-memory",
  });

  let encoderError: Error | null = null;
  const encoder = new VideoEncoder({
    output: (chunk, meta) => {
      muxer.addVideoChunk(chunk, meta);
    },
    error: (err) => {
      encoderError = err instanceof Error ? err : new Error(String(err));
    },
  });

  const frameDurationUs = Math.round(1_000_000 / opts.fps);
  const keyFrameInterval = opts.fps * 2;

  try {
    encoder.configure({
      codec: H264_CODEC,
      width,
      height,
      bitrate: bitrateBps,
      framerate: opts.fps,
      avc: { format: "avc" },
      latencyMode: "quality",
    });

    for (let frameIndex = 0; frameIndex < totalFrames; frameIndex++) {
      throwIfAborted(signal);
      if (encoderError) {
        throw encoderError;
      }

      const timeSec = frameIndex / opts.fps;
      const evalState = evaluateFinaleState(timeSec, opts.durations, evalContext);
      app.renderAtEvalState(evalState, width, height);

      while (encoder.encodeQueueSize >= ENCODE_QUEUE_LIMIT) {
        throwIfAborted(signal);
        if (encoderError) {
          throw encoderError;
        }
        await sleepMs(4);
      }

      const frame = new VideoFrame(canvas, {
        timestamp: frameIndex * frameDurationUs,
        duration: frameDurationUs,
      });
      try {
        encoder.encode(frame, { keyFrame: frameIndex % keyFrameInterval === 0 });
      } finally {
        frame.close();
      }

      onProgress({
        phase: "encoding",
        frameIndex: frameIndex + 1,
        totalFrames,
        timeSec,
        fraction: (frameIndex + 1) / totalFrames,
        codecLabel: H264_LABEL,
      });
    }

    throwIfAborted(signal);
    if (encoderError) {
      throw encoderError;
    }

    onProgress({
      phase: "finalizing",
      frameIndex: totalFrames,
      totalFrames,
      timeSec: getTotalFinaleDuration(opts.durations),
      fraction: 1,
      codecLabel: H264_LABEL,
    });

    await encoder.flush();
    muxer.finalize();

    const placeSlug = sanitizeFilenameSegment(opts.placeId);
    return {
      blob: new Blob([target.buffer], { type: "video/mp4" }),
      filename: `point-cloud-globe-${placeSlug}-${width}x${height}-${opts.fps}fps.mp4`,
      codecLabel: H264_LABEL,
      usedFallback: false,
    };
  } finally {
    if (encoder.state !== "closed") {
      encoder.close();
    }
  }
}

async function encodeWithWebmFallback(
  app: DirectorHost,
  opts: FinaleExportOptions,
  evalContext: FinaleEvalContext,
  width: number,
  height: number,
  totalFrames: number,
  bitrateBps: number,
  onProgress: (progress: ExportProgress) => void,
  signal: AbortSignal,
): Promise<ExportResult> {
  const canvas = app.getCanvas();
  if (typeof MediaRecorder === "undefined" || typeof canvas.captureStream !== "function") {
    throw new Error(
      "Neither WebCodecs H.264 nor MediaRecorder canvas capture is supported in this browser.",
    );
  }

  const mimeType = pickSupportedWebmMime();
  const codecLabel = `WebM Fallback (${mimeType || "video/webm"})`;

  const firstState = evaluateFinaleState(0, opts.durations, evalContext);
  app.renderAtEvalState(firstState, width, height);

  const stream = canvas.captureStream(opts.fps);
  const chunks: Blob[] = [];
  const recorder = mimeType
    ? new MediaRecorder(stream, {
        mimeType,
        videoBitsPerSecond: bitrateBps,
      })
    : new MediaRecorder(stream, { videoBitsPerSecond: bitrateBps });

  recorder.ondataavailable = (event: BlobEvent) => {
    if (event.data.size > 0) {
      chunks.push(event.data);
    }
  };

  const stoppedPromise = new Promise<void>((resolve, reject) => {
    recorder.onstop = () => resolve();
    recorder.onerror = () => {
      reject(new Error("MediaRecorder failed while encoding WebM fallback."));
    };
  });

  const frameIntervalMs = 1000 / opts.fps;

  try {
    recorder.start(250);

    for (let frameIndex = 0; frameIndex < totalFrames; frameIndex++) {
      throwIfAborted(signal);
      const timeSec = frameIndex / opts.fps;
      const evalState = evaluateFinaleState(timeSec, opts.durations, evalContext);
      app.renderAtEvalState(evalState, width, height);

      onProgress({
        phase: "encoding",
        frameIndex: frameIndex + 1,
        totalFrames,
        timeSec,
        fraction: (frameIndex + 1) / totalFrames,
        codecLabel,
      });

      await sleepMs(frameIntervalMs);
    }

    throwIfAborted(signal);

    onProgress({
      phase: "finalizing",
      frameIndex: totalFrames,
      totalFrames,
      timeSec: getTotalFinaleDuration(opts.durations),
      fraction: 1,
      codecLabel,
    });

    recorder.stop();
    await stoppedPromise;

    const placeSlug = sanitizeFilenameSegment(opts.placeId);
    return {
      blob: new Blob(chunks, { type: mimeType || "video/webm" }),
      filename: `point-cloud-globe-${placeSlug}-${width}x${height}-${opts.fps}fps.webm`,
      codecLabel,
      usedFallback: true,
    };
  } finally {
    if (recorder.state !== "inactive") {
      recorder.stop();
    }
    void stoppedPromise.catch(() => undefined);
    for (const track of stream.getTracks()) {
      track.stop();
    }
  }
}

/**
 * Exports the deterministic finale timeline as an H.264 MP4 via WebCodecs +
 * `mp4-muxer`, automatically falling back to `MediaRecorder` WebM when
 * WebCodecs H.264 encoding is unavailable. Always restores the interactive
 * viewport and unpauses the render loop in `finally`.
 */
export async function exportFinaleVideo(
  app: DirectorHost,
  opts: FinaleExportOptions,
  onProgress: (progress: ExportProgress) => void,
  signal: AbortSignal,
): Promise<ExportResult> {
  const width = toEvenDim(opts.width);
  const height = toEvenDim(opts.height);
  const bitrateBps = Math.max(500_000, Math.round(opts.bitrateMbps * 1_000_000));
  const totalDuration = getTotalFinaleDuration(opts.durations);
  const totalFrames = Math.max(1, Math.round(totalDuration * opts.fps));
  const evalContext = buildEvalContext(app, opts);

  opts.onCaptureVisibilityChange?.(true);
  app.pauseInteractiveLoop(true);

  try {
    throwIfAborted(signal);
    const useWebCodecs = await isWebCodecsH264Supported(
      width,
      height,
      opts.fps,
      bitrateBps,
    );
    const preparingLabel = useWebCodecs ? H264_LABEL : "WebM Fallback";
    onProgress({
      phase: "preparing",
      frameIndex: 0,
      totalFrames,
      timeSec: 0,
      fraction: 0,
      codecLabel: preparingLabel,
    });

    await app.preloadPlaceForDirector(opts.placeId, opts.startPhotoId);
    throwIfAborted(signal);

    if (useWebCodecs) {
      return await encodeWithWebCodecsMp4(
        app,
        opts,
        evalContext,
        width,
        height,
        totalFrames,
        bitrateBps,
        onProgress,
        signal,
      );
    }

    return await encodeWithWebmFallback(
      app,
      opts,
      evalContext,
      width,
      height,
      totalFrames,
      bitrateBps,
      onProgress,
      signal,
    );
  } finally {
    app.restoreInteractiveViewport();
    app.pauseInteractiveLoop(false);
    opts.onCaptureVisibilityChange?.(false);
  }
}
