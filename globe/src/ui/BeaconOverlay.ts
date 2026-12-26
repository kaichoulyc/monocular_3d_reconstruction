import type { PlaceEntry } from "../types/manifest";
import type { ClusterMarker, ViewportSize } from "../scene/Clustering";

export interface PositionedBeacon {
  marker: ClusterMarker;
  anchorX: number;
  anchorY: number;
  x: number;
  y: number;
  halfW: number;
  halfH: number;
}

export interface BeaconOverlayCallbacks {
  onSelectCluster: (marker: ClusterMarker) => void;
  onSelectPlace: (place: PlaceEntry) => void;
}

const VIEWPORT_PAD_PX = 16;
const MAX_OFFSET_PX = 84;
const PILL_HEIGHT_PX = 30;
const PILL_HALF_H = PILL_HEIGHT_PX * 0.5;
const GAP_X_PX = 8;
const GAP_Y_PX = 6;
const SVG_NS = "http://www.w3.org/2000/svg";

function estimatePillHalfWidth(label: string, kind: "place" | "cluster"): number {
  const base = kind === "cluster" ? 66 : 62;
  const charPx = 6.2;
  return Math.max(54, (base + label.length * charPx) * 0.5);
}

function clamp(value: number, min: number, max: number): number {
  if (min > max) {
    return (min + max) * 0.5;
  }
  return Math.max(min, Math.min(max, value));
}

/**
 * Applies gentle deterministic screen-space vertical/radial separation to
 * colliding beacon pills (e.g., same-city spots once clustering relaxes near
 * max zoom) while clamping each pill inside the viewport bounds.
 */
export function deoverlapMarkers(
  markers: ClusterMarker[],
  viewport: ViewportSize,
): PositionedBeacon[] {
  const placed: PositionedBeacon[] = markers.map((marker) => ({
    marker,
    anchorX: marker.screenX,
    anchorY: marker.screenY,
    x: marker.screenX,
    y: marker.screenY,
    halfW: estimatePillHalfWidth(marker.label, marker.kind),
    halfH: PILL_HALF_H,
  }));

  if (placed.length <= 1) {
    for (const item of placed) {
      item.x = clamp(
        item.x,
        VIEWPORT_PAD_PX,
        Math.max(VIEWPORT_PAD_PX, viewport.width - VIEWPORT_PAD_PX),
      );
      item.y = clamp(
        item.y,
        VIEWPORT_PAD_PX,
        Math.max(VIEWPORT_PAD_PX, viewport.height - VIEWPORT_PAD_PX),
      );
    }
    return placed;
  }

  // Deterministic ordering keeps fanned-out stacks stable frame to frame.
  placed.sort((a, b) => a.marker.id.localeCompare(b.marker.id));

  const iterations = 6;
  for (let iter = 0; iter < iterations; iter++) {
    for (let i = 0; i < placed.length; i++) {
      for (let j = i + 1; j < placed.length; j++) {
        const a = placed[i];
        const b = placed[j];
        const overlapX = a.halfW + b.halfW + GAP_X_PX - Math.abs(b.x - a.x);
        const overlapY = a.halfH + b.halfH + GAP_Y_PX - Math.abs(b.y - a.y);
        if (overlapX <= 0 || overlapY <= 0) {
          continue;
        }

        // Prefer compact vertical fan-out for wide short horizontal pills.
        const dy = b.y - a.y;
        const dirY = dy === 0 ? 1 : Math.sign(dy);
        const pushY = overlapY * 0.52;
        a.y -= dirY * pushY;
        b.y += dirY * pushY;
      }
    }

    for (const item of placed) {
      const dx = item.x - item.anchorX;
      const dy = item.y - item.anchorY;
      const dist = Math.hypot(dx, dy);
      if (dist > MAX_OFFSET_PX) {
        const scale = MAX_OFFSET_PX / dist;
        item.x = item.anchorX + dx * scale;
        item.y = item.anchorY + dy * scale;
      }
      item.x = clamp(
        item.x,
        VIEWPORT_PAD_PX,
        Math.max(VIEWPORT_PAD_PX, viewport.width - VIEWPORT_PAD_PX),
      );
      item.y = clamp(
        item.y,
        VIEWPORT_PAD_PX,
        Math.max(VIEWPORT_PAD_PX, viewport.height - VIEWPORT_PAD_PX),
      );
    }
  }

  return placed;
}

export class BeaconOverlay {
  private readonly root: HTMLDivElement;
  private readonly leadersSvg: SVGSVGElement;
  private readonly pillsLayer: HTMLDivElement;
  private readonly buttons = new Map<string, HTMLButtonElement>();
  private readonly markerData = new Map<string, ClusterMarker>();
  private readonly callbacks: BeaconOverlayCallbacks;
  private visible = true;

  constructor(parent: HTMLElement, callbacks: BeaconOverlayCallbacks) {
    this.callbacks = callbacks;

    this.root = document.createElement("div");
    this.root.className = "beacon-overlay";
    this.root.setAttribute("aria-label", "Globe locations");

    this.leadersSvg = document.createElementNS(SVG_NS, "svg");
    this.leadersSvg.setAttribute("class", "beacon-leaders");
    this.leadersSvg.setAttribute("aria-hidden", "true");

    this.pillsLayer = document.createElement("div");
    this.pillsLayer.className = "beacon-pills";

    this.root.appendChild(this.leadersSvg);
    this.root.appendChild(this.pillsLayer);
    parent.appendChild(this.root);
  }

  setVisible(visible: boolean): void {
    if (this.visible === visible) {
      return;
    }
    this.visible = visible;
    this.root.classList.toggle("is-hidden", !visible);
    if (!visible) {
      this.leadersSvg.replaceChildren();
    }
  }

  update(markers: ClusterMarker[], viewport: ViewportSize): void {
    if (!this.visible) {
      return;
    }

    const placed = deoverlapMarkers(markers, viewport);
    const activeIds = new Set<string>();
    const leaderFragment = document.createDocumentFragment();

    this.leadersSvg.setAttribute("viewBox", `0 0 ${viewport.width} ${viewport.height}`);
    this.leadersSvg.setAttribute("width", String(viewport.width));
    this.leadersSvg.setAttribute("height", String(viewport.height));

    for (const item of placed) {
      const { marker, x, y, anchorX, anchorY } = item;
      activeIds.add(marker.id);
      this.markerData.set(marker.id, marker);

      let btn = this.buttons.get(marker.id);
      if (!btn) {
        btn = this.createButton(marker);
        this.buttons.set(marker.id, btn);
        this.pillsLayer.appendChild(btn);
      }

      btn.classList.toggle("is-cluster", marker.kind === "cluster");
      btn.style.transform = `translate3d(${x.toFixed(1)}px, ${y.toFixed(1)}px, 0) translate(-50%, -50%)`;
      btn.style.opacity = marker.opacity.toFixed(3);
      btn.style.pointerEvents = marker.opacity > 0.12 ? "auto" : "none";

      const labelEl = btn.querySelector(".beacon-label");
      if (labelEl && labelEl.textContent !== marker.label) {
        labelEl.textContent = marker.label;
      }

      const offsetDist = Math.hypot(x - anchorX, y - anchorY);
      if (offsetDist > 6 && marker.opacity > 0.12) {
        const line = document.createElementNS(SVG_NS, "line");
        line.setAttribute("x1", anchorX.toFixed(1));
        line.setAttribute("y1", anchorY.toFixed(1));
        line.setAttribute("x2", x.toFixed(1));
        line.setAttribute("y2", y.toFixed(1));
        line.setAttribute("stroke-opacity", (marker.opacity * 0.55).toFixed(3));
        leaderFragment.appendChild(line);

        const dot = document.createElementNS(SVG_NS, "circle");
        dot.setAttribute("cx", anchorX.toFixed(1));
        dot.setAttribute("cy", anchorY.toFixed(1));
        dot.setAttribute("r", "2.5");
        dot.setAttribute("fill-opacity", (marker.opacity * 0.9).toFixed(3));
        leaderFragment.appendChild(dot);
      }
    }

    this.leadersSvg.replaceChildren(leaderFragment);

    for (const [id, btn] of this.buttons.entries()) {
      if (!activeIds.has(id)) {
        btn.remove();
        this.buttons.delete(id);
        this.markerData.delete(id);
      }
    }
  }

  dispose(): void {
    this.buttons.clear();
    this.markerData.clear();
    this.root.remove();
  }

  private createButton(marker: ClusterMarker): HTMLButtonElement {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "beacon-pill";
    btn.dataset.markerId = marker.id;
    btn.setAttribute(
      "aria-label",
      marker.kind === "cluster"
        ? `Zoom into ${marker.region} (${marker.count} places)`
        : `Open ${marker.label}`,
    );

    const dot = document.createElement("span");
    dot.className = "beacon-dot";
    dot.setAttribute("aria-hidden", "true");

    const label = document.createElement("span");
    label.className = "beacon-label";
    label.textContent = marker.label;

    const plus = document.createElement("span");
    plus.className = "beacon-plus";
    plus.setAttribute("aria-hidden", "true");
    plus.textContent = "+";

    btn.appendChild(dot);
    btn.appendChild(label);
    btn.appendChild(plus);

    btn.addEventListener("click", (event) => {
      event.stopPropagation();
      const latest = this.markerData.get(marker.id);
      if (!latest) {
        return;
      }
      if (latest.kind === "cluster") {
        this.callbacks.onSelectCluster(latest);
      } else if (latest.places[0]) {
        this.callbacks.onSelectPlace(latest.places[0]);
      }
    });

    return btn;
  }
}
