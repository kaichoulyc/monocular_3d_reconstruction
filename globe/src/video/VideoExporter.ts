import { ArrayBufferTarget, Muxer } from "mp4-muxer";
import type { DirectorHost, FinaleDurations } from "../types/state";
import {
  evaluateFinaleState,
  getTotalFinaleDuration,
  resolveExportDims,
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

interface H264LevelSpec {
  codec: string;
  maxMbs: number;
  maxMbPerSec: number;
}

const H264_LEVEL_SPECS: readonly H264LevelSpec[] = [
  { codec: "avc1.640028", maxMbs: 8_192, maxMbPerSec: 245_760 }, // Level 4.0
  { codec: "avc1.64002a", maxMbs: 8_704, maxMbPerSec: 522_240 }, // Level 4.2
  { codec: "avc1.640033", maxMbs: 36_864, maxMbPerSec: 983_040 }, // Level 5.1
  { codec: "avc1.640034", maxMbs: 36_864, maxMbPerSec: 2_073_600 }, // Level 5.2
];
const ENCODE_QUEUE_LIMIT = 4;
const WEBM_MIME_CANDIDATES = [
  "video/webm;codecs=vp9",
  "video/webm;codecs=vp8",
  "video/webm",
] as const;

function formatH264Label(codec: string): string {
  return `H.264 High Profile (${codec}) · MP4`;
}

/**
 * Returns candidate H.264 High Profile codec strings ordered from the
 * lowest level meeting the requested macroblock capacity up through Level 5.2.
 */
export function selectH264CodecCandidates(
  width: number,
  height: number,
  fps: number,
): string[] {
  const dims = resolveExportDims("match", width, height);
  const frameMbs = Math.ceil(dims.width / 16) * Math.ceil(dims.height / 16);
  const mbPerSec = frameMbs * Math.max(1, fps);
  const sufficient = H264_LEVEL_SPECS.filter(
    (spec) => spec.maxMbs >= frameMbs && spec.maxMbPerSec >= mbPerSec,
  ).map((spec) => spec.codec);

  if (sufficient.length > 0) {
    return sufficient;
  }
  return [H264_LEVEL_SPECS[H264_LEVEL_SPECS.length - 1].codec];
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
 * Probes WebCodecs H.264 High Profile levels sufficient for the requested
 * output dimensions and frame rate, returning the first supported codec string
 * or `null` if none are available.
 */
export async function findSupportedH264Codec(
  width: number,
  height: number,
  fps: number,
  bitrateBps: number,
): Promise<string | null> {
  if (
    typeof VideoEncoder === "undefined" ||
    typeof VideoFrame === "undefined" ||
    typeof VideoEncoder.isConfigSupported !== "function"
  ) {
    return null;
  }

  const dims = resolveExportDims("match", width, height);
  const safeBitrate = Math.max(500_000, Math.round(bitrateBps));
  const candidates = selectH264CodecCandidates(dims.width, dims.height, fps);

  for (const codec of candidates) {
    try {
      const support = await VideoEncoder.isConfigSupported({
        codec,
        width: dims.width,
        height: dims.height,
        bitrate: safeBitrate,
        framerate: fps,
        avc: { format: "avc" },
      });
      if (support.supported === true) {
        return codec;
      }
    } catch {
      // Try next higher H.264 level candidate.
    }
  }
  return null;
}

/**
 * Checks whether the current browser supports WebCodecs H.264 High Profile
 * encoding for the requested output dimensions and rate.
 */
export async function isWebCodecsH264Supported(
  width: number,
  height: number,
  fps: number,
  bitrateBps: number,
): Promise<boolean> {
  return (await findSupportedH264Codec(width, height, fps, bitrateBps)) !== null;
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
  h264Codec: string,
  width: number,
  height: number,
  totalFrames: number,
  bitrateBps: number,
  onProgress: (progress: ExportProgress) => void,
  signal: AbortSignal,
): Promise<ExportResult> {
  const codecLabel = formatH264Label(h264Codec);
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
      codec: h264Codec,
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
        codecLabel,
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
      codecLabel,
    });

    await encoder.flush();
    if (encoderError) {
      throw encoderError;
    }
    muxer.finalize();

    const placeSlug = sanitizeFilenameSegment(opts.placeId);
    return {
      blob: new Blob([target.buffer], { type: "video/mp4" }),
      filename: `point-cloud-globe-${placeSlug}-${width}x${height}-${opts.fps}fps.mp4`,
      codecLabel,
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

  const chunks: Blob[] = [];
  const frameIntervalMs = 1000 / opts.fps;
  let stream: MediaStream | null = null;
  let recorder: MediaRecorder | null = null;
  let stoppedPromise: Promise<void> | null = null;

  try {
    stream = canvas.captureStream(opts.fps);
    recorder = mimeType
      ? new MediaRecorder(stream, {
          mimeType,
          videoBitsPerSecond: bitrateBps,
        })
      : new MediaRecorder(stream, { videoBitsPerSecond: bitrateBps });

    const activeRecorder = recorder;
    activeRecorder.ondataavailable = (event: BlobEvent) => {
      if (event.data.size > 0) {
        chunks.push(event.data);
      }
    };

    stoppedPromise = new Promise<void>((resolve, reject) => {
      activeRecorder.onstop = () => resolve();
      activeRecorder.onerror = () => {
        reject(new Error("MediaRecorder failed while encoding WebM fallback."));
      };
    });

    activeRecorder.start(250);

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

    activeRecorder.stop();
    await stoppedPromise;

    const placeSlug = sanitizeFilenameSegment(opts.placeId);
    return {
      blob: new Blob(chunks, { type: mimeType || "video/webm" }),
      filename: `point-cloud-globe-${placeSlug}-${width}x${height}-${opts.fps}fps.webm`,
      codecLabel,
      usedFallback: true,
    };
  } finally {
    if (recorder && recorder.state !== "inactive") {
      recorder.stop();
    }
    if (stoppedPromise) {
      void stoppedPromise.catch(() => undefined);
    }
    if (stream) {
      for (const track of stream.getTracks()) {
        track.stop();
      }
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
  const { width, height } = resolveExportDims("match", opts.width, opts.height);
  const bitrateBps = Math.max(500_000, Math.round(opts.bitrateMbps * 1_000_000));
  const totalDuration = getTotalFinaleDuration(opts.durations);
  const totalFrames = Math.max(1, Math.round(totalDuration * opts.fps));
  const evalContext = buildEvalContext(app, opts);

  opts.onCaptureVisibilityChange?.(true);
  app.pauseInteractiveLoop(true);

  try {
    throwIfAborted(signal);
    const h264Codec = await findSupportedH264Codec(
      width,
      height,
      opts.fps,
      bitrateBps,
    );
    const preparingLabel = h264Codec
      ? formatH264Label(h264Codec)
      : "WebM Fallback";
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

    if (h264Codec) {
      return await encodeWithWebCodecsMp4(
        app,
        opts,
        evalContext,
        h264Codec,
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
