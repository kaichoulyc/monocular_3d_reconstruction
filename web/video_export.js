export const VIDEO_CANDIDATES = [
  { mimeType: "video/mp4;codecs=avc1.42E01E", ext: "mp4" },
  { mimeType: "video/mp4;codecs=avc1", ext: "mp4" },
  { mimeType: "video/mp4", ext: "mp4" },
  { mimeType: "video/webm;codecs=vp9", ext: "webm" },
  { mimeType: "video/webm;codecs=vp8", ext: "webm" },
  { mimeType: "video/webm", ext: "webm" },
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

export async function recordLoopVideo(
  viewer,
  {
    durationMs = 4000,
    fps = 30,
    maxEdge = 1280,
    bitrate = 8_000_000,
    onProgress,
  } = {},
) {
  if (!viewer?.scene) {
    throw new Error("Load a 3D scene before exporting a video.");
  }
  if (
    typeof MediaRecorder === "undefined" ||
    typeof viewer.canvas?.captureStream !== "function"
  ) {
    throw new Error("This browser does not support video recording from WebGL.");
  }

  const { width, height } = exportVideoSize(
    viewer.scene.width,
    viewer.scene.height,
    maxEdge,
  );
  const maxAngle = viewer.maxTiltForSize(width, height);
  const supportCheck =
    typeof MediaRecorder.isTypeSupported === "function"
      ? type => MediaRecorder.isTypeSupported(type)
      : null;
  const { mimeType, ext } = pickVideoMimeType(supportCheck);

  viewer.beginExport(width, height);
  viewer.setExportAngles(loopOrbitAngles(0, maxAngle));

  const stream = viewer.canvas.captureStream(fps);
  const options = mimeType
    ? { mimeType, videoBitsPerSecond: bitrate }
    : { videoBitsPerSecond: bitrate };
  const recorder = new MediaRecorder(stream, options);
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
          viewer.setExportAngles(loopOrbitAngles(progress, maxAngle));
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
