const stages = [
  ["upload", "Upload photo"],
  ["queue", "Wait for processor"],
  ["load", "Load models"],
  ["prepare", "Prepare image"],
  ["patch", "NPU patch encoder"],
  ["assemble", "CPU tile assembly"],
  ["image", "NPU image encoder"],
  ["decode", "CPU decoder"],
  ["predict", "Run model"],
  ["pack", "Pack preview"],
  ["preview", "Load 3D preview"],
];
const layeredStages = [
  ["upload", "Upload photo"],
  ["queue", "Wait for processor"],
  ["load", "Load models"],
  ["segment", "Segment subject"],
  ["inpaint", "Inpaint background"],
  ["predict_bg", "Background 3D"],
  ["predict_fg", "Foreground 3D"],
  ["merge", "Merge layers"],
  ["pack", "Pack preview"],
  ["preview", "Load 3D preview"],
];
const rknnStages = new Set(["patch", "assemble", "image", "decode"]);

function duration(seconds) {
  if (seconds < .1) return "<0.1 s";
  if (seconds < 60) return `${seconds.toFixed(1)} s`;
  return `${Math.floor(seconds / 60)}m ${(seconds % 60).toFixed(1)}s`;
}

export class Workflow {
  constructor(list, total, summary) {
    this.list = list;
    this.total = total;
    this.summary = summary;
    this.rows = new Map();
    this.snapshot = { current: null, seconds: {} };
  }

  configure(backend, mode = "full") {
    this.rows.clear();
    const rows = [];
    const activeStages = mode === "layered" && backend !== "rknn" ? layeredStages : stages;
    for (const [name, label] of activeStages) {
      if (activeStages === stages &&
          ((name === "predict" && backend === "rknn") ||
          (rknnStages.has(name) && backend !== "rknn"))) continue;
      const row = document.createElement("li");
      const title = document.createElement("span");
      const time = document.createElement("time");
      const meter = document.createElement("span");
      meter.className = "stage-meter";
      meter.setAttribute("aria-hidden", "true");
      title.textContent = label;
      time.textContent = "—";
      row.append(title, time, meter);
      rows.push(row);
      this.rows.set(name, { row, time, label, value: 0 });
    }
    this.list.replaceChildren(...rows);
    this.update(this.snapshot);
  }

  update(snapshot, summary = "") {
    this.snapshot = snapshot;
    this.received = performance.now();
    this.summary.textContent = summary;
    clearInterval(this.ticker);
    this.render();
    if (snapshot.current) this.ticker = setInterval(() => this.render(), 100);
  }

  render() {
    const { current, seconds } = this.snapshot;
    let total = 0;
    let slowest = null;
    for (const [name, entry] of this.rows) {
      const active = current === name;
      if (active) entry.row.setAttribute("aria-current", "step");
      else entry.row.removeAttribute("aria-current");
      const secondsAtLastPoll = seconds[name];
      const value = active
        ? (secondsAtLastPoll ?? 0) + (performance.now() - this.received) / 1000
        : secondsAtLastPoll;
      entry.value = value ?? 0;
      if (value === undefined) {
        entry.time.textContent = "—";
        entry.time.removeAttribute("datetime");
        continue;
      }
      entry.time.textContent = duration(value);
      entry.time.dateTime = `PT${value.toFixed(3)}S`;
      total += value;
      if (slowest === null || value > slowest.value) slowest = { name, value };
    }

    for (const [name, entry] of this.rows) {
      entry.row.toggleAttribute("data-slowest", !current && slowest?.name === name);
      const share = slowest?.value ? entry.value / slowest.value : 0;
      entry.row.style.setProperty("--stage-share", String(share));
    }
    this.total.textContent = slowest ? duration(total) : "—";
    if (!current && slowest && !this.summary.textContent) {
      const { label } = this.rows.get(slowest.name);
      this.summary.textContent = `${label} took the longest · ${duration(slowest.value)}`;
    }
  }
}
