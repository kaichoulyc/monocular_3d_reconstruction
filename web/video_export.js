export const VIDEO_CANDIDATES = [
  { mimeType: "video/mp4;codecs=avc1.640034", ext: "mp4" },
  { mimeType: "video/mp4;codecs=avc1.640033", ext: "mp4" },
  { mimeType: "video/mp4;codecs=avc1.64002a", ext: "mp4" },
  { mimeType: "video/mp4;codecs=avc1.640028", ext: "mp4" },
  { mimeType: "video/mp4;codecs=avc1.4d0033", ext: "mp4" },
  { mimeType: "video/mp4;codecs=avc1.4d002a", ext: "mp4" },
  { mimeType: "video/mp4;codecs=avc1.4d0028", ext: "mp4" },
  { mimeType: "video/mp4;codecs=avc1.420028", ext: "mp4" },
  { mimeType: "video/mp4;codecs=avc1.42E01F", ext: "mp4" },
  { mimeType: "video/mp4;codecs=avc1.42E01E", ext: "mp4" },
  { mimeType: "video/mp4;codecs=avc1", ext: "mp4" },
  { mimeType: "video/mp4", ext: "mp4" },
  { mimeType: "video/webm;codecs=vp9", ext: "webm" },
  { mimeType: "video/webm;codecs=vp8", ext: "webm" },
  { mimeType: "video/webm", ext: "webm" },
];

export const WEBCODECS_H264_CODECS = [
  "avc1.640034",
  "avc1.640033",
  "avc1.64002a",
  "avc1.640028",
  "avc1.4d0033",
  "avc1.4d002a",
  "avc1.4d0028",
  "avc1.420028",
  "avc1.42E01F",
];

export function recommendedVideoBitrate(
  width,
  height,
  fps = 30,
  quality = "high",
) {
  const safeW = Math.max(2, Number(width) || 1920);
  const safeH = Math.max(2, Number(height) || 1080);
  const safeFps = Math.max(10, Number(fps) || 30);
  const pixels = safeW * safeH;
  const bpp = quality === "ultra" ? 0.55 : 0.39;
  const raw = Math.round(pixels * safeFps * bpp);
  return Math.max(8_000_000, Math.min(90_000_000, raw));
}

export function pickVideoMimeType(isTypeSupported) {
  if (typeof isTypeSupported === "function") {
    for (const candidate of VIDEO_CANDIDATES) {
      if (isTypeSupported(candidate.mimeType)) {
        return { ...candidate };
      }
    }
  }
  return { mimeType: "", ext: "webm" };
}

export async function pickWebCodecsConfig(
  width,
  height,
  fps,
  bitrate,
  isConfigSupported,
) {
  if (typeof isConfigSupported !== "function") return null;
  for (const codec of WEBCODECS_H264_CODECS) {
    const candidates = [
      {
        codec,
        width,
        height,
        bitrate,
        bitrateMode: "variable",
        framerate: fps,
        avc: { format: "avc" },
      },
      {
        codec,
        width,
        height,
        bitrate,
        framerate: fps,
        avc: { format: "avc" },
      },
    ];
    for (const config of candidates) {
      try {
        const result = await isConfigSupported(config);
        if (result?.supported) {
          return { ...config, ...(result.config || {}), codec };
        }
      } catch {
        // Probe the next H.264 profile/level or drop bitrateMode.
      }
    }
  }
  return null;
}

export function exportVideoSize(width, height, maxEdge = 1280) {
  const safeW = Math.max(2, Number(width) || 2);
  const safeH = Math.max(2, Number(height) || 2);
  const longest = Math.max(safeW, safeH);
  const scale = longest > maxEdge ? maxEdge / longest : 1;
  return {
    width: Math.max(2, Math.round((safeW * scale) / 2) * 2),
    height: Math.max(2, Math.round((safeH * scale) / 2) * 2),
  };
}

export function loopOrbitAngles(progress, maxAngle, verticalRatio = 0.5) {
  const theta = progress * Math.PI * 2;
  const rx = maxAngle * 0.9;
  const ry = rx * verticalRatio;
  return [rx * Math.sin(theta), -ry * Math.cos(theta)];
}

export function presetOrbitAngles(
  progress,
  maxAngle,
  { preset = "subtle_drift", intensity = 0.35 } = {},
) {
  const t = Math.max(0, Math.min(1, Number(progress) || 0));
  const k = Math.max(0, Math.min(1, Number.isFinite(Number(intensity)) ? Number(intensity) : 0.35));
  if (preset === "living_still" || k <= 0) return [0, 0];
  if (preset === "classic_orbit") return loopOrbitAngles(t, maxAngle);
  const theta = t * Math.PI * 2;
  const rx = maxAngle * k;
  if (preset === "gentle_arc") {
    return [rx * Math.sin(theta), -rx * 0.18 * (Math.cos(theta) - 1)];
  }
  if (preset === "ken_burns") {
    const s = 0.5 - 0.5 * Math.cos(theta);
    return [(s - 0.5) * rx * 1.2, 0];
  }
  if (preset === "slow_push") {
    return [0, rx * 0.08 * (1 - Math.cos(theta))];
  }
  // subtle_drift
  return [rx * Math.sin(theta), rx * 0.08 * (1 - Math.cos(theta))];
}

function splatSmootherstep(t) {
  const u = Math.max(0, Math.min(1, t));
  return u * u * u * (u * (u * 6 - 15) + 10);
}

export function remapSplatHoldProgress(tSec, timeline) {
  const startHoldSec = Math.max(0, Number(timeline?.startHoldSec) || 0);
  const endHoldSec = Math.max(0, Number(timeline?.endHoldSec) || 0);
  const motionSec = Math.max(0.1, Number(timeline?.motionSec) || 6);
  const t = Number(tSec) || 0;
  let u = 0;
  if (t >= startHoldSec + motionSec) u = 1;
  else if (t > startHoldSec) u = (t - startHoldSec) / motionSec;
  return startHoldSec > 0 || endHoldSec > 0 ? splatSmootherstep(u) : u;
}

export function evaluateSplatOverlayOpacity(tSec, timeline, overlayTransition) {
  if (!overlayTransition?.enabled) return 0;
  const t = Math.max(0, Number(tSec) || 0);
  const startHoldSec = Math.max(0, Number(timeline?.startHoldSec) || 0);
  const endHoldSec = Math.max(0, Number(timeline?.endHoldSec) || 0);
  const totalSec = Math.max(
    0.1,
    Number(timeline?.totalDurationSec) || startHoldSec + 6 + endHoldSec,
  );
  const introRaw = Number(overlayTransition.intro_s);
  const introS = Math.max(0.2, Math.min(6, Number.isFinite(introRaw) ? introRaw : 1.2));
  const introStart = Math.max(0, startHoldSec - introS);
  const introEnd = introStart + introS;
  let introAlpha = 0;
  if (t <= introStart) introAlpha = 1;
  else if (t < introEnd) introAlpha = 1 - splatSmootherstep((t - introStart) / introS);

  let outroAlpha = 0;
  if (overlayTransition.outro_enabled) {
    const outroRaw = Number(overlayTransition.outro_s);
    const outroS = Math.max(0.2, Math.min(6, Number.isFinite(outroRaw) ? outroRaw : 1.2));
    const outroStart = Math.max(0, Math.min(totalSec - outroS, totalSec - endHoldSec));
    const outroEnd = outroStart + outroS;
    if (t >= outroEnd) outroAlpha = 1;
    else if (t > outroStart) outroAlpha = splatSmootherstep((t - outroStart) / outroS);
  }
  return Math.max(0, Math.min(1, Math.max(introAlpha, outroAlpha)));
}

function loadSplatOverlayImage(url) {
  if (!url || typeof Image === "undefined") return Promise.resolve(null);
  return new Promise(resolve => {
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

function compositeSplatOverlay(webglCanvas, overlayImg, alpha, compCanvas, compCtx) {
  if (!overlayImg || !compCanvas || !compCtx || alpha <= 0) {
    return webglCanvas;
  }
  const { width, height } = compCanvas;
  compCtx.clearRect(0, 0, width, height);
  compCtx.drawImage(webglCanvas, 0, 0, width, height);
  const imgW = overlayImg.naturalWidth || overlayImg.width || width;
  const imgH = overlayImg.naturalHeight || overlayImg.height || height;
  const drawH = height;
  const drawW = drawH * (imgW / Math.max(1, imgH));
  const drawX = (width - drawW) * 0.5;
  compCtx.save();
  compCtx.globalAlpha = Math.max(0, Math.min(1, alpha));
  compCtx.drawImage(overlayImg, drawX, 0, drawW, drawH);
  compCtx.restore();
  return compCanvas;
}

function throwIfAborted(signal) {
  if (signal?.aborted) {
    const err = new Error("Video export cancelled.");
    err.name = "AbortError";
    throw err;
  }
}

export async function transcodeToMp4(blob, fetchImpl = globalThis.fetch) {
  if (typeof fetchImpl !== "function") {
    throw new Error("MP4 conversion is unavailable in this environment.");
  }
  const response = await fetchImpl("/api/video/mp4", {
    method: "POST",
    headers: { "Content-Type": blob.type || "video/webm" },
    body: blob,
  });
  if (!response.ok) {
    const detail = await response.text().catch(() => "");
    throw new Error(detail || `MP4 conversion failed (${response.status}).`);
  }
  return {
    blob: await response.blob(),
    ext: "mp4",
    mimeType: "video/mp4",
  };
}

async function recordWithWebCodecs({
  viewer,
  width,
  height,
  maxAngle,
  angleForProgress = progress => loopOrbitAngles(progress, maxAngle),
  overlayAlphaAtTime = () => 0,
  overlayImg = null,
  compCanvas = null,
  compCtx = null,
  durationMs,
  fps,
  codecConfig,
  onProgress,
  signal,
  loadMuxer = () => import("mp4-muxer"),
  VideoEncoderCtor = globalThis.VideoEncoder,
  VideoFrameCtor = globalThis.VideoFrame,
}) {
  const { Muxer, ArrayBufferTarget } = await loadMuxer();
  const target = new ArrayBufferTarget();
  const muxer = new Muxer({
    target,
    video: { codec: "avc", width, height },
    fastStart: "in-memory",
  });
  const totalFrames = Math.max(2, Math.round((durationMs / 1000) * fps));
  const frameDurationUs = Math.round(1_000_000 / fps);
  let encoderError = null;
  let chunksReceived = 0;
  let hasDecoderConfig = false;

  const encoder = new VideoEncoderCtor({
    output: (chunk, meta) => {
      chunksReceived += 1;
      const desc = meta?.decoderConfig?.description;
      if ((desc?.byteLength ?? desc?.length ?? 0) > 0) {
        hasDecoderConfig = true;
      }
      muxer.addVideoChunk(chunk, meta);
    },
    error: err => {
      encoderError = err instanceof Error ? err : new Error(String(err));
    },
  });

  viewer.beginExport(width, height);
  try {
    encoder.configure(codecConfig);
    for (let frameIndex = 0; frameIndex < totalFrames; frameIndex += 1) {
      throwIfAborted(signal);
      if (encoderError) throw encoderError;
      const progress = frameIndex / totalFrames;
      const tSec = progress * (durationMs / 1000);
      viewer.setExportAngles(angleForProgress(progress));
      const frameSource = compositeSplatOverlay(
        viewer.canvas,
        overlayImg,
        overlayImg ? overlayAlphaAtTime(tSec) : 0,
        compCanvas,
        compCtx,
      );
      const frame = new VideoFrameCtor(frameSource, {
        timestamp: frameIndex * frameDurationUs,
        duration: frameDurationUs,
      });
      try {
        encoder.encode(frame, {
          keyFrame: frameIndex === 0 || frameIndex % fps === 0,
        });
      } finally {
        frame.close();
      }
      onProgress?.((frameIndex + 1) / totalFrames);
      if (encoder.encodeQueueSize > 4 || frameIndex % 4 === 3) {
        await new Promise(resolve => setTimeout(resolve, 0));
      }
    }
    throwIfAborted(signal);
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
    };
  } finally {
    if (encoder.state !== "closed") {
      try {
        encoder.close();
      } catch {
        // Ignore close errors after failure.
      }
    }
    viewer.endExport();
  }
}

async function recordWithMediaRecorder({
  viewer,
  width,
  height,
  maxAngle,
  angleForProgress = progress => loopOrbitAngles(progress, maxAngle),
  overlayAlphaAtTime = () => 0,
  overlayImg = null,
  compCanvas = null,
  compCtx = null,
  durationMs,
  fps,
  bitrate,
  onProgress,
  signal,
  MediaRecorderCtor = globalThis.MediaRecorder,
}) {
  const captureSource = overlayImg && compCanvas && compCtx ? compCanvas : viewer.canvas;
  if (
    typeof MediaRecorderCtor === "undefined" ||
    typeof captureSource?.captureStream !== "function"
  ) {
    throw new Error("This browser does not support video recording from WebGL.");
  }

  const supportCheck =
    typeof MediaRecorderCtor.isTypeSupported === "function"
      ? type => MediaRecorderCtor.isTypeSupported(type)
      : null;
  const { mimeType, ext } = pickVideoMimeType(supportCheck);

  const drawFrame = progress => {
    viewer.setExportAngles(angleForProgress(progress));
    if (overlayImg && compCanvas && compCtx) {
      const alpha = overlayAlphaAtTime(progress * (durationMs / 1000));
      compCtx.clearRect(0, 0, compCanvas.width, compCanvas.height);
      compCtx.drawImage(viewer.canvas, 0, 0, compCanvas.width, compCanvas.height);
      if (alpha > 0) {
        compositeSplatOverlay(viewer.canvas, overlayImg, alpha, compCanvas, compCtx);
      }
    }
  };

  viewer.beginExport(width, height);
  drawFrame(0);

  const stream = captureSource.captureStream(fps);
  const options = mimeType
    ? { mimeType, videoBitsPerSecond: bitrate }
    : { videoBitsPerSecond: bitrate };
  const recorder = new MediaRecorderCtor(stream, options);
  const chunks = [];

  const done = new Promise((resolve, reject) => {
    recorder.ondataavailable = event => {
      if (event.data && event.data.size > 0) chunks.push(event.data);
    };
    recorder.onerror = event => {
      reject(event?.error || new Error("Video recording failed."));
    };
    recorder.onstop = () => {
      const actualMime = recorder.mimeType || mimeType || `video/${ext}`;
      const actualExt = actualMime.includes("mp4") ? "mp4" : ext;
      resolve({
        blob: new Blob(chunks, { type: actualMime }),
        ext: actualExt,
        mimeType: actualMime,
      });
    };
  });

  try {
    recorder.start();
    const startTime = performance.now();
    await new Promise((resolve, reject) => {
      const step = now => {
        try {
          throwIfAborted(signal);
          const elapsed = Math.max(0, now - startTime);
          const progress = Math.min(1, elapsed / durationMs);
          drawFrame(progress);
          onProgress?.(progress);
          if (elapsed >= durationMs) {
            resolve();
            return;
          }
          requestAnimationFrame(step);
        } catch (error) {
          reject(error);
        }
      };
      requestAnimationFrame(step);
    });
    if (recorder.state !== "inactive") {
      recorder.stop();
    }
    return await done;
  } finally {
    if (recorder.state !== "inactive") {
      try {
        recorder.stop();
      } catch {
        // Ignore stop errors during abort cleanup.
      }
    }
    for (const track of stream.getTracks()) {
      track.stop();
    }
    viewer.endExport();
  }
}

export async function recordLoopVideo(
  viewer,
  {
    durationMs,
    fps = 30,
    maxEdge = 1920,
    bitrate,
    preset = "subtle_drift",
    intensity = 0.35,
    startHoldSec = 0,
    endHoldSec = 0,
    overlayImageUrl = null,
    overlayTransition = null,
    signal,
    onProgress,
    loadMuxer,
    VideoEncoderCtor = globalThis.VideoEncoder,
    VideoFrameCtor = globalThis.VideoFrame,
    MediaRecorderCtor = globalThis.MediaRecorder,
    transcodeToMp4Impl = transcodeToMp4,
  } = {},
) {
  if (!viewer?.scene) {
    throw new Error("Load a 3D scene before exporting a video.");
  }

  const { width, height } = exportVideoSize(
    viewer.scene.width,
    viewer.scene.height,
    maxEdge,
  );
  const motionSec = Math.max(0.1, (durationMs ?? 6000) / 1000);
  const safeStartHold = Math.max(0, Number(startHoldSec) || 0);
  const safeEndHold = Math.max(0, Number(endHoldSec) || 0);
  const timeline = {
    motionSec,
    startHoldSec: safeStartHold,
    endHoldSec: safeEndHold,
    totalDurationSec: safeStartHold + motionSec + safeEndHold,
  };
  const effectiveDurationMs = timeline.totalDurationSec * 1000;
  const effectiveBitrate = bitrate ?? recommendedVideoBitrate(width, height, fps);
  const maxAngle = viewer.maxTiltForSize(width, height);
  const angleForProgress = progress => {
    const tSec = progress * timeline.totalDurationSec;
    const camU = remapSplatHoldProgress(tSec, timeline);
    return presetOrbitAngles(camU, maxAngle, { preset, intensity });
  };
  const overlayAlphaAtTime = tSec =>
    evaluateSplatOverlayOpacity(tSec, timeline, overlayTransition);

  const overlayImg =
    overlayTransition?.enabled && overlayImageUrl && typeof document !== "undefined"
      ? await loadSplatOverlayImage(overlayImageUrl)
      : null;
  let compCanvas = null;
  let compCtx = null;
  if (overlayImg && typeof document !== "undefined") {
    compCanvas = document.createElement("canvas");
    compCanvas.width = width;
    compCanvas.height = height;
    compCtx = compCanvas.getContext("2d");
  }

  if (
    VideoEncoderCtor &&
    VideoFrameCtor &&
    typeof VideoEncoderCtor.isConfigSupported === "function"
  ) {
    const codecConfig = await pickWebCodecsConfig(
      width,
      height,
      fps,
      effectiveBitrate,
      cfg => VideoEncoderCtor.isConfigSupported(cfg),
    );
    if (codecConfig) {
      try {
        return await recordWithWebCodecs({
          viewer,
          width,
          height,
          maxAngle,
          angleForProgress,
          overlayAlphaAtTime,
          overlayImg,
          compCanvas,
          compCtx,
          durationMs: effectiveDurationMs,
          fps,
          codecConfig,
          onProgress,
          signal,
          loadMuxer,
          VideoEncoderCtor,
          VideoFrameCtor,
        });
      } catch (err) {
        if (err?.name === "AbortError") throw err;
        // Fall back to MediaRecorder + MP4 transcode below.
      }
    }
  }

  const recorded = await recordWithMediaRecorder({
    viewer,
    width,
    height,
    maxAngle,
    angleForProgress,
    overlayAlphaAtTime,
    overlayImg,
    compCanvas,
    compCtx,
    durationMs: effectiveDurationMs,
    fps,
    bitrate: effectiveBitrate,
    onProgress,
    signal,
    MediaRecorderCtor,
  });
  if (recorded.ext === "mp4") {
    return recorded;
  }
  return await transcodeToMp4Impl(recorded.blob);
}
