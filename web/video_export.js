export const VIDEO_CANDIDATES = [
  { mimeType: "video/mp4;codecs=avc1.640028", ext: "mp4" },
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
  "avc1.640028",
  "avc1.4d0028",
  "avc1.420028",
  "avc1.42E01F",
];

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
    const config = {
      codec,
      width,
      height,
      bitrate,
      framerate: fps,
      avc: { format: "avc" },
    };
    try {
      const result = await isConfigSupported(config);
      if (result?.supported) {
        return { ...config, ...(result.config || {}), codec };
      }
    } catch {
      // Probe the next H.264 profile/level.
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

export function turntableOrbitAngles(progress, pitchAmplitude = 0.06) {
  const theta = progress * Math.PI * 2;
  const pitch = -pitchAmplitude * Math.sin(theta);
  return [theta, pitch === 0 ? 0 : pitch];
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
  durationMs,
  fps,
  codecConfig,
  onProgress,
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
      if (encoderError) throw encoderError;
      viewer.setExportAngles(angleForProgress(frameIndex / totalFrames));
      const frame = new VideoFrameCtor(viewer.canvas, {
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
  durationMs,
  fps,
  bitrate,
  onProgress,
  MediaRecorderCtor = globalThis.MediaRecorder,
}) {
  if (
    typeof MediaRecorderCtor === "undefined" ||
    typeof viewer.canvas?.captureStream !== "function"
  ) {
    throw new Error("This browser does not support video recording from WebGL.");
  }

  const supportCheck =
    typeof MediaRecorderCtor.isTypeSupported === "function"
      ? type => MediaRecorderCtor.isTypeSupported(type)
      : null;
  const { mimeType, ext } = pickVideoMimeType(supportCheck);

  viewer.beginExport(width, height);
  viewer.setExportAngles(angleForProgress(0));

  const stream = viewer.canvas.captureStream(fps);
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
          const elapsed = Math.max(0, now - startTime);
          const progress = Math.min(1, elapsed / durationMs);
          viewer.setExportAngles(angleForProgress(progress));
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
    maxEdge = 1280,
    bitrate = 8_000_000,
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
  const is360 = viewer.scene.orbit_mode === "360";
  const effectiveDurationMs = durationMs ?? (is360 ? 6000 : 4000);
  const maxAngle = is360 ? 0 : viewer.maxTiltForSize(width, height);
  const angleForProgress = is360
    ? progress => turntableOrbitAngles(progress)
    : progress => loopOrbitAngles(progress, maxAngle);

  if (
    VideoEncoderCtor &&
    VideoFrameCtor &&
    typeof VideoEncoderCtor.isConfigSupported === "function"
  ) {
    const codecConfig = await pickWebCodecsConfig(
      width,
      height,
      fps,
      bitrate,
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
          durationMs: effectiveDurationMs,
          fps,
          codecConfig,
          onProgress,
          loadMuxer,
          VideoEncoderCtor,
          VideoFrameCtor,
        });
      } catch {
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
    durationMs: effectiveDurationMs,
    fps,
    bitrate,
    onProgress,
    MediaRecorderCtor,
  });
  if (recorded.ext === "mp4") {
    return recorded;
  }
  return await transcodeToMp4Impl(recorded.blob);
}
