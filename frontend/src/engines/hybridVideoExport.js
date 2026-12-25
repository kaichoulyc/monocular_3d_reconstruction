/**
 * Deterministic offline video export for HybridEngine (Three.js + SparkJS).
 * Supports High (in-browser WebCodecs H.264 High Profile + mp4-muxer) and
 * Ultra (server-side FFmpeg libx264 CRF 14 PNG frame sequence).
 */

import {
  cancelVideoSession,
  createVideoSession,
  finalizeVideoSession,
  uploadVideoFrame,
} from "../lib/api.js";
import {
  pickWebCodecsConfig,
  recommendedVideoBitrate,
} from "../../../web/video_export.js";
import { createCameraMotionSampler } from "./cameraPath.js";

function throwIfAborted(signal) {
  if (signal?.aborted) {
    const err = new Error("Video export cancelled.");
    err.name = "AbortError";
    throw err;
  }
}

/**
 * Compute even pixel dimensions with the longest edge equal to `longEdge`,
 * always matching `aspectRatio` (upscaling small viewports cleanly).
 */
export function resolveExportDimensions(aspectRatio, longEdge = 1920) {
  const aspect =
    Number.isFinite(aspectRatio) && aspectRatio > 0.1 && aspectRatio < 10
      ? aspectRatio
      : 16 / 9;
  const edge = Math.max(256, Math.min(4096, Math.round(Number(longEdge) || 1920)));
  let rawW;
  let rawH;
  if (aspect >= 1) {
    rawW = edge;
    rawH = edge / aspect;
  } else {
    rawH = edge;
    rawW = edge * aspect;
  }
  return {
    width: Math.max(2, Math.round(rawW / 2) * 2),
    height: Math.max(2, Math.round(rawH / 2) * 2),
  };
}

function resolveAspectRatio(engine, aspectRatio) {
  if (Number.isFinite(aspectRatio) && aspectRatio > 0.1) return aspectRatio;
  const hw = engine?.state?.cameraMeta?.image_hw;
  if (Array.isArray(hw) && hw.length === 2 && hw[0] > 0 && hw[1] > 0) {
    return hw[1] / hw[0];
  }
  const canvas = engine?.getCanvas?.();
  if (canvas?.clientWidth > 0 && canvas?.clientHeight > 0) {
    return canvas.clientWidth / canvas.clientHeight;
  }
  return 16 / 9;
}

function canvasToPngBlob(canvas) {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) resolve(blob);
      else reject(new Error("Failed to capture canvas PNG frame."));
    }, "image/png");
  });
}

function loadOverlayImage(url) {
  if (!url || typeof Image === "undefined") return Promise.resolve(null);
  return new Promise((resolve) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = async () => {
      try {
        if (typeof img.decode === "function") await img.decode();
      } catch {
        // Ignore decode rejection when onload already succeeded.
      }
      resolve(img);
    };
    img.onerror = () => resolve(null);
    img.src = url;
  });
}

function drawVerticalAlignedOverlay(ctx, img, width, height, alpha) {
  const imgW = img.naturalWidth || img.width || width;
  const imgH = img.naturalHeight || img.height || height;
  const drawH = height;
  const drawW = drawH * (imgW / Math.max(1, imgH));
  const drawX = (width - drawW) * 0.5;
  ctx.save();
  ctx.globalAlpha = Math.max(0, Math.min(1, alpha));
  ctx.drawImage(img, drawX, 0, drawW, drawH);
  ctx.restore();
}

function prepareFrameCanvas(webglCanvas, overlayImg, alpha, compCanvas, compCtx) {
  if (!overlayImg || !compCanvas || !compCtx || alpha <= 0) {
    return webglCanvas;
  }
  const { width, height } = compCanvas;
  compCtx.clearRect(0, 0, width, height);
  compCtx.drawImage(webglCanvas, 0, 0, width, height);
  drawVerticalAlignedOverlay(compCtx, overlayImg, width, height, alpha);
  return compCanvas;
}

function frameTimeSec(index, totalFrames, totalDurationSec, isOneWay) {
  if (isOneWay) {
    return (index / Math.max(1, totalFrames - 1)) * totalDurationSec;
  }
  return (index / totalFrames) * totalDurationSec;
}

async function encodeWithServerFfmpeg({
  engine,
  width,
  height,
  fps,
  totalFrames,
  totalDurationSec,
  sampler,
  overlayImg,
  compCanvas,
  compCtx,
  crf,
  preset,
  onProgress,
  signal,
}) {
  const webglCanvas = engine.getCanvas();
  const { session_id: sessionId } = await createVideoSession({
    width,
    height,
    fps,
    crf,
    preset,
  });
  try {
    for (let i = 0; i < totalFrames; i += 1) {
      throwIfAborted(signal);
      const t = frameTimeSec(i, totalFrames, totalDurationSec, sampler.isOneWay);
      const pose = sampler.evaluateAtTime(t);
      const overlayAlpha = overlayImg ? sampler.overlayOpacityAtTime(t) : 0;
      await engine.renderOfflineFrame(t, pose);
      const frameCanvas = prepareFrameCanvas(
        webglCanvas,
        overlayImg,
        overlayAlpha,
        compCanvas,
        compCtx,
      );
      const pngBlob = await canvasToPngBlob(frameCanvas);
      await uploadVideoFrame(sessionId, i, pngBlob, signal);
      onProgress?.({
        frame: i + 1,
        totalFrames,
        phase: "rendering",
        width,
        height,
        progress: (i + 1) / totalFrames,
      });
    }
    throwIfAborted(signal);
    onProgress?.({
      frame: totalFrames,
      totalFrames,
      phase: "encoding",
      width,
      height,
      progress: 1,
    });
    const blob = await finalizeVideoSession(sessionId, signal);
    return { blob, ext: "mp4", mimeType: "video/mp4", width, height };
  } catch (err) {
    void cancelVideoSession(sessionId);
    throw err;
  }
}

async function encodeWithWebCodecs({
  engine,
  width,
  height,
  fps,
  totalFrames,
  totalDurationSec,
  sampler,
  overlayImg,
  compCanvas,
  compCtx,
  codecConfig,
  onProgress,
  signal,
}) {
  const { Muxer, ArrayBufferTarget } = await import("mp4-muxer");
  const target = new ArrayBufferTarget();
  const muxer = new Muxer({
    target,
    video: { codec: "avc", width, height },
    fastStart: "in-memory",
  });

  const frameDurationUs = Math.round(1_000_000 / fps);
  let encoderError = null;
  let chunksReceived = 0;
  let hasDecoderConfig = false;

  const encoder = new VideoEncoder({
    output: (chunk, meta) => {
      chunksReceived += 1;
      const desc = meta?.decoderConfig?.description;
      if ((desc?.byteLength ?? desc?.length ?? 0) > 0) {
        hasDecoderConfig = true;
      }
      muxer.addVideoChunk(chunk, meta);
    },
    error: (err) => {
      encoderError = err instanceof Error ? err : new Error(String(err));
    },
  });

  const webglCanvas = engine.getCanvas();
  try {
    encoder.configure(codecConfig);
    for (let i = 0; i < totalFrames; i += 1) {
      throwIfAborted(signal);
      if (encoderError) throw encoderError;
      const t = frameTimeSec(i, totalFrames, totalDurationSec, sampler.isOneWay);
      const pose = sampler.evaluateAtTime(t);
      const overlayAlpha = overlayImg ? sampler.overlayOpacityAtTime(t) : 0;
      await engine.renderOfflineFrame(t, pose);
      const frameCanvas = prepareFrameCanvas(
        webglCanvas,
        overlayImg,
        overlayAlpha,
        compCanvas,
        compCtx,
      );

      const frame = new VideoFrame(frameCanvas, {
        timestamp: i * frameDurationUs,
        duration: frameDurationUs,
      });
      try {
        encoder.encode(frame, { keyFrame: i === 0 || i % fps === 0 });
      } finally {
        frame.close();
      }
      onProgress?.({
        frame: i + 1,
        totalFrames,
        phase: "rendering",
        width,
        height,
        progress: (i + 1) / totalFrames,
      });
      if (encoder.encodeQueueSize > 3 || i % 3 === 2) {
        await new Promise((resolve) => setTimeout(resolve, 0));
      }
    }
    throwIfAborted(signal);
    onProgress?.({
      frame: totalFrames,
      totalFrames,
      phase: "encoding",
      width,
      height,
      progress: 1,
    });
    await encoder.flush();
    if (encoderError) throw encoderError;
    if (chunksReceived === 0 || !hasDecoderConfig) {
      throw new Error("WebCodecs encoder did not emit AVC decoder configuration.");
    }
    muxer.finalize();
    return {
      blob: new Blob([target.buffer], { type: "video/mp4" }),
      ext: "mp4",
      mimeType: "video/mp4",
      width,
      height,
    };
  } finally {
    if (encoder.state !== "closed") {
      try {
        encoder.close();
      } catch {
        // Ignore close errors during teardown.
      }
    }
  }
}

export async function exportHybridVideo(
  engine,
  {
    cameraMotion,
    durationSec = 6,
    fps = 30,
    resolution = 1920,
    quality = "high",
    aspectRatio,
    overlayImageUrl = null,
    ffmpegAvailable = false,
    onProgress,
    signal,
  } = {},
) {
  if (!engine) {
    throw new Error("Hybrid 3D viewport is not ready.");
  }
  const safeDuration = Math.max(1, Number(durationSec) || 6);
  const safeFps = Math.max(10, Math.min(60, Math.round(Number(fps) || 30)));
  const aspect = resolveAspectRatio(engine, aspectRatio);
  const { width, height } = resolveExportDimensions(aspect, resolution);
  const homePose = engine.getHomeCameraPose();
  const sampler = createCameraMotionSampler(cameraMotion, homePose, safeDuration);
  const totalDurationSec = sampler.timeline.totalDurationSec;
  const totalFrames = Math.max(2, Math.round(totalDurationSec * safeFps));

  const overlayImg =
    sampler.motion.overlay_transition.enabled && overlayImageUrl
      ? await loadOverlayImage(overlayImageUrl)
      : null;
  let compCanvas = null;
  let compCtx = null;
  if (overlayImg && typeof document !== "undefined") {
    compCanvas = document.createElement("canvas");
    compCanvas.width = width;
    compCanvas.height = height;
    compCtx = compCanvas.getContext("2d");
  }

  engine.beginOfflineExport(width, height, { loopDurationSec: totalDurationSec });
  try {
    if (quality === "ultra") {
      return await encodeWithServerFfmpeg({
        engine,
        width,
        height,
        fps: safeFps,
        totalFrames,
        totalDurationSec,
        sampler,
        overlayImg,
        compCanvas,
        compCtx,
        crf: 14,
        preset: "slow",
        onProgress,
        signal,
      });
    }

    const bitrate = recommendedVideoBitrate(width, height, safeFps, quality);
    if (
      typeof globalThis.VideoEncoder === "function" &&
      typeof globalThis.VideoFrame === "function" &&
      typeof globalThis.VideoEncoder.isConfigSupported === "function"
    ) {
      const codecConfig = await pickWebCodecsConfig(
        width,
        height,
        safeFps,
        bitrate,
        (cfg) => globalThis.VideoEncoder.isConfigSupported(cfg),
      );
      if (codecConfig) {
        try {
          return await encodeWithWebCodecs({
            engine,
            width,
            height,
            fps: safeFps,
            totalFrames,
            totalDurationSec,
            sampler,
            overlayImg,
            compCanvas,
            compCtx,
            codecConfig,
            onProgress,
            signal,
          });
        } catch (err) {
          if (err?.name === "AbortError") throw err;
          if (!ffmpegAvailable) throw err;
        }
      }
    }

    if (ffmpegAvailable) {
      return await encodeWithServerFfmpeg({
        engine,
        width,
        height,
        fps: safeFps,
        totalFrames,
        totalDurationSec,
        sampler,
        overlayImg,
        compCanvas,
        compCtx,
        crf: 15,
        preset: "medium",
        onProgress,
        signal,
      });
    }

    throw new Error(
      "WebCodecs H.264 encoder is unavailable for this resolution and FFmpeg is not installed.",
    );
  } finally {
    engine.endOfflineExport();
  }
}
