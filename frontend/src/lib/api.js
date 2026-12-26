export async function parseJsonResponse(response) {
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(data.detail || `The server returned ${response.status}.`);
  }
  return data;
}

async function parseBlobResponse(response) {
  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(data.detail || `The server returned ${response.status}.`);
  }
  return response.blob();
}

export async function fetchStatus() {
  const resp = await fetch("/api/status", { cache: "no-store" });
  return parseJsonResponse(resp);
}

export async function fetchExampleManifest() {
  const resp = await fetch("/assets/example.json", { cache: "no-cache" });
  return parseJsonResponse(resp);
}

export async function createGenerationJob(file, options) {
  const { mode, quality, autoObjects, exportMeshes, objectPreset, filename } = options;
  const baseQuery =
    mode === "full"
      ? `mode=full&quality=${encodeURIComponent(quality)}&auto_objects=${autoObjects}&export_meshes=${exportMeshes}&object_preset=${encodeURIComponent(objectPreset)}`
      : `mode=${encodeURIComponent(mode)}`;
  const query = filename
    ? `${baseQuery}&filename=${encodeURIComponent(filename)}`
    : baseQuery;
  const resp = await fetch(`/api/jobs?${query}`, {
    method: "POST",
    body: file,
  });
  return parseJsonResponse(resp);
}

export async function fetchJob(jobId) {
  const resp = await fetch(`/api/jobs/${jobId}`, { cache: "no-store" });
  return parseJsonResponse(resp);
}

export async function reconstructJobJson(jobId, payload) {
  const resp = await fetch(`/api/jobs/${jobId}/reconstruct`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonResponse(resp);
}

export async function reconstructJobMultipart(jobId, formData) {
  const resp = await fetch(`/api/jobs/${jobId}/reconstruct`, {
    method: "POST",
    body: formData,
  });
  return parseJsonResponse(resp);
}

export async function exportFocusImageJson(jobId, payload) {
  const resp = await fetch(`/api/jobs/${jobId}/focus-image`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseBlobResponse(resp);
}

export async function exportFocusImageMultipart(jobId, formData) {
  const resp = await fetch(`/api/jobs/${jobId}/focus-image`, {
    method: "POST",
    body: formData,
  });
  return parseBlobResponse(resp);
}

export async function refineMaskBiRefNetJson(jobId) {
  const resp = await fetch(`/api/jobs/${jobId}/refine-birefnet`, {
    method: "POST",
  });
  return parseBlobResponse(resp);
}

export async function refineMaskBiRefNetMultipart(jobId, formData) {
  const resp = await fetch(`/api/jobs/${jobId}/refine-birefnet`, {
    method: "POST",
    body: formData,
  });
  return parseBlobResponse(resp);
}

export async function predictSamPoints(jobId, payload) {
  const resp = await fetch(`/api/jobs/${jobId}/sam-points`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseBlobResponse(resp);
}

export async function predictSamText(jobId, payload) {
  const resp = await fetch(`/api/jobs/${jobId}/sam-text`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonResponse(resp);
}

export async function fetchMaskBlob(url) {
  const resp = await fetch(url, { cache: "no-store" });
  return parseBlobResponse(resp);
}

export function deleteJob(jobId) {
  return fetch(`/api/jobs/${jobId}`, { method: "DELETE" }).catch(() => {});
}

export async function importSplatFile(file) {
  const resp = await fetch(
    `/api/scenes/import?filename=${encodeURIComponent(file.name)}`,
    { method: "POST", body: file },
  );
  return parseJsonResponse(resp);
}

export async function preparePlyExport(url) {
  const resp = await fetch(url, { method: "POST" });
  return parseJsonResponse(resp);
}

export async function fetchAutosaves() {
  const resp = await fetch("/api/autosaves", { cache: "no-store" });
  return parseJsonResponse(resp);
}

export async function fetchAutosaveFolder(folder) {
  const resp = await fetch(`/api/autosaves/${encodeURIComponent(folder)}`, {
    cache: "no-store",
  });
  return parseJsonResponse(resp);
}

export async function uploadAutosaveFolder(folder, formData) {
  const resp = await fetch(
    `/api/autosaves/import?folder=${encodeURIComponent(folder)}`,
    { method: "POST", body: formData },
  );
  return parseJsonResponse(resp);
}

export async function fetchSceneEffects(sceneRef) {
  const resp = await fetch(
    `/api/scenes/${encodeURIComponent(sceneRef)}/effects`,
    { cache: "no-store" },
  );
  return parseJsonResponse(resp);
}

export async function saveSceneEffects(sceneRef, effects) {
  const resp = await fetch(
    `/api/scenes/${encodeURIComponent(sceneRef)}/effects`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(effects),
    },
  );
  return parseJsonResponse(resp);
}

export async function triggerAutoLights(sceneRef) {
  const resp = await fetch(
    `/api/scenes/${encodeURIComponent(sceneRef)}/effects/auto-lights`,
    { method: "POST" },
  );
  return parseJsonResponse(resp);
}

export async function triggerExtractProps(sceneRef, payload) {
  const resp = await fetch(
    `/api/scenes/${encodeURIComponent(sceneRef)}/effects/extract-props`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload || {}),
    },
  );
  return parseJsonResponse(resp);
}

export async function patchPropsVisibility(sceneRef, updates) {
  const resp = await fetch(
    `/api/scenes/${encodeURIComponent(sceneRef)}/props/visibility`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ updates: updates || {} }),
    },
  );
  return parseJsonResponse(resp);
}

export async function removeSceneProps(sceneRef, payload) {
  const resp = await fetch(
    `/api/scenes/${encodeURIComponent(sceneRef)}/props/remove`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload || {}),
    },
  );
  return parseJsonResponse(resp);
}

export async function triggerCutoutInpaintProps(sceneRef, payload) {
  const resp = await fetch(
    `/api/scenes/${encodeURIComponent(sceneRef)}/props/cutout-inpaint`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload || {}),
    },
  );
  return parseJsonResponse(resp);
}

export async function triggerRestoreStreet(sceneRef) {
  const resp = await fetch(
    `/api/scenes/${encodeURIComponent(sceneRef)}/props/restore-street`,
    { method: "POST" },
  );
  return parseJsonResponse(resp);
}

export async function triggerAutoWater(sceneRef) {
  const resp = await fetch(
    `/api/scenes/${encodeURIComponent(sceneRef)}/effects/auto-water`,
    { method: "POST" },
  );
  return parseJsonResponse(resp);
}

export async function triggerAiWaterFlow(sceneRef) {
  const resp = await fetch(
    `/api/scenes/${encodeURIComponent(sceneRef)}/effects/ai-water-flow`,
    { method: "POST" },
  );
  return parseJsonResponse(resp);
}

export async function uploadFlowMapPng(sceneRef, pngBlob) {
  const resp = await fetch(
    `/api/scenes/${encodeURIComponent(sceneRef)}/effects/flow-map`,
    {
      method: "PUT",
      headers: { "Content-Type": "image/png" },
      body: pngBlob,
    },
  );
  if (!resp.ok) {
    throw new Error(`Failed saving flow_map.png (HTTP ${resp.status})`);
  }
}

export async function createVideoSession({
  width,
  height,
  fps,
  crf = 14,
  preset = "slow",
}) {
  const resp = await fetch("/api/video/sessions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ width, height, fps, crf, preset }),
  });
  return parseJsonResponse(resp);
}

export async function uploadVideoFrame(sessionId, index, pngBlob, signal) {
  const resp = await fetch(
    `/api/video/sessions/${encodeURIComponent(sessionId)}/frames/${index}`,
    {
      method: "PUT",
      headers: { "Content-Type": "image/png" },
      body: pngBlob,
      signal,
    },
  );
  if (!resp.ok) {
    const data = await resp.json().catch(() => ({}));
    throw new Error(data.detail || `Failed uploading frame ${index}.`);
  }
}

export async function finalizeVideoSession(sessionId, signal) {
  const resp = await fetch(
    `/api/video/sessions/${encodeURIComponent(sessionId)}/finalize`,
    {
      method: "POST",
      signal,
    },
  );
  return parseBlobResponse(resp);
}

export function cancelVideoSession(sessionId) {
  if (!sessionId) return Promise.resolve();
  return fetch(`/api/video/sessions/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
  }).catch(() => {});
}

export async function exportSceneToBlender(sceneRef, payload) {
  const resp = await fetch(
    `/api/scenes/${encodeURIComponent(sceneRef)}/blender/export`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload || {}),
    },
  );
  return parseJsonResponse(resp);
}

export function getBlenderScriptUrl(sceneRef) {
  return `/api/scenes/${encodeURIComponent(sceneRef)}/blender/script`;
}

export function getBlenderBlendUrl(sceneRef) {
  return `/api/scenes/${encodeURIComponent(sceneRef)}/blender/blend`;
}

export function getBlenderGlbUrl(sceneRef) {
  return `/api/scenes/${encodeURIComponent(sceneRef)}/blender/meshes.glb`;
}
