const BUCKETS = 65536;
const NEAR_CULL_Z = 0.01;
const counts = new Uint32Array(BUCKETS);
const f32BitsBuf = new ArrayBuffer(4);
const f32View = new Float32Array(f32BitsBuf);
const u32View = new Uint32Array(f32BitsBuf);

let positions = null;
let keys = new Uint16Array(0);
let order = new Uint32Array(0);
let visIndices = new Uint32Array(0);
let visDepthBits = new Uint32Array(0);

function ensureCapacity(count) {
  if (keys.length < count) keys = new Uint16Array(count);
  if (order.length < count) order = new Uint32Array(count);
}

function ensureVisCapacity(count) {
  if (visIndices.length < count) visIndices = new Uint32Array(count);
  if (visDepthBits.length < count) visDepthBits = new Uint32Array(count);
}

function sortLinear(count, viewDir) {
  ensureCapacity(count);
  if (count === 0) return new Uint32Array(0);

  const vx = viewDir[0];
  const vy = viewDir[1];
  const vz = viewDir[2];
  let minD = Infinity;
  let maxD = -Infinity;
  for (let i = 0; i < count; i += 1) {
    const base = i * 3;
    const d = vx * positions[base] + vy * positions[base + 1] + vz * positions[base + 2];
    if (d < minD) minD = d;
    if (d > maxD) maxD = d;
  }

  if (!(maxD > minD)) {
    for (let i = 0; i < count; i += 1) order[i] = i;
    return order.slice(0, count);
  }

  counts.fill(0);
  const scale = (BUCKETS - 1) / (maxD - minD);
  for (let i = 0; i < count; i += 1) {
    const base = i * 3;
    const d = vx * positions[base] + vy * positions[base + 1] + vz * positions[base + 2];
    let bucket = ((maxD - d) * scale) | 0;
    if (bucket < 0) bucket = 0;
    else if (bucket >= BUCKETS) bucket = BUCKETS - 1;
    keys[i] = bucket;
    counts[bucket] += 1;
  }

  let offset = 0;
  for (let b = 0; b < BUCKETS; b += 1) {
    const c = counts[b];
    counts[b] = offset;
    offset += c;
  }

  for (let i = 0; i < count; i += 1) {
    const bucket = keys[i];
    order[counts[bucket]] = i;
    counts[bucket] += 1;
  }

  return order.slice(0, count);
}

function sortLogDepth(count, viewDir, cameraPos) {
  ensureCapacity(count);
  ensureVisCapacity(count);
  if (count === 0) return new Uint32Array(0);

  const vx = viewDir[0];
  const vy = viewDir[1];
  const vz = viewDir[2];
  const cx = cameraPos[0];
  const cy = cameraPos[1];
  const cz = cameraPos[2];

  let visCount = 0;
  let minBits = 0xFFFFFFFF;
  let maxBits = 0;
  for (let i = 0; i < count; i += 1) {
    const base = i * 3;
    const d =
      vx * (positions[base] - cx) +
      vy * (positions[base + 1] - cy) +
      vz * (positions[base + 2] - cz);
    if (!(d > NEAR_CULL_Z)) continue;
    f32View[0] = d;
    const bits = u32View[0];
    visIndices[visCount] = i;
    visDepthBits[visCount] = bits;
    if (bits < minBits) minBits = bits;
    if (bits > maxBits) maxBits = bits;
    visCount += 1;
  }

  if (visCount === 0) return new Uint32Array(0);
  if (maxBits === minBits) return visIndices.slice(0, visCount);

  counts.fill(0);
  const scale = (BUCKETS - 1) / (maxBits - minBits);
  for (let i = 0; i < visCount; i += 1) {
    let bucket = ((maxBits - visDepthBits[i]) * scale) | 0;
    if (bucket < 0) bucket = 0;
    else if (bucket >= BUCKETS) bucket = BUCKETS - 1;
    keys[i] = bucket;
    counts[bucket] += 1;
  }

  let offset = 0;
  for (let b = 0; b < BUCKETS; b += 1) {
    const c = counts[b];
    counts[b] = offset;
    offset += c;
  }

  for (let i = 0; i < visCount; i += 1) {
    const bucket = keys[i];
    order[counts[bucket]] = visIndices[i];
    counts[bucket] += 1;
  }

  return order.slice(0, visCount);
}

function sortActive(activeCount, viewDir, cameraPos) {
  const total = positions ? Math.floor(positions.length / 3) : 0;
  const count = Math.min(Math.max(0, activeCount | 0), total);
  if (Array.isArray(cameraPos) && cameraPos.length === 3) {
    return sortLogDepth(count, viewDir, cameraPos);
  }
  return sortLinear(count, viewDir);
}

self.onmessage = event => {
  const msg = event.data;
  if (!msg) return;
  if (msg.type === "init") {
    positions = msg.positions instanceof Float32Array ? msg.positions : null;
    if (positions) {
      const n = Math.floor(positions.length / 3);
      ensureCapacity(n);
      ensureVisCapacity(n);
    }
    return;
  }
  if (msg.type === "sort") {
    if (!positions) return;
    const requestedCount = Math.max(0, msg.activeCount | 0);
    const out = sortActive(requestedCount, msg.viewDir, msg.cameraPos);
    self.postMessage(
      {
        type: "sorted",
        generation: msg.generation,
        epoch: msg.epoch,
        activeCount: out.length,
        requestedCount,
        viewDir: msg.viewDir,
        cameraPos: msg.cameraPos ?? null,
        order: out,
      },
      [out.buffer],
    );
  }
};
