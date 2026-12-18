const BUCKETS = 65536;
const counts = new Uint32Array(BUCKETS);
let positions = null;
let keys = new Uint16Array(0);
let order = new Uint32Array(0);

function ensureCapacity(count) {
  if (keys.length < count) keys = new Uint16Array(count);
  if (order.length < count) order = new Uint32Array(count);
}

function sortActive(activeCount, viewDir) {
  const total = positions ? Math.floor(positions.length / 3) : 0;
  const count = Math.min(Math.max(0, activeCount | 0), total);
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

self.onmessage = event => {
  const msg = event.data;
  if (!msg) return;
  if (msg.type === "init") {
    positions = msg.positions instanceof Float32Array ? msg.positions : null;
    if (positions) ensureCapacity(Math.floor(positions.length / 3));
    return;
  }
  if (msg.type === "sort") {
    if (!positions) return;
    const out = sortActive(msg.activeCount, msg.viewDir);
    self.postMessage(
      {
        type: "sorted",
        generation: msg.generation,
        epoch: msg.epoch,
        activeCount: out.length,
        viewDir: msg.viewDir,
        order: out,
      },
      [out.buffer],
    );
  }
};
