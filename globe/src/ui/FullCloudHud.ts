import type { PhotoEntry, PlaceEntry } from "../types/manifest";

export interface FullCloudHudCallbacks {
  onBack: () => void;
  onResetView: () => void;
  onToggleLivingShift: () => void;
}

export interface FullCloudHudState {
  visible: boolean;
  opacity: number;
  place: PlaceEntry | null;
  photo: PhotoEntry | null;
  livingShiftEnabled: boolean;
  loading: boolean;
  error: string | null;
}

export class FullCloudHud {
  private readonly root: HTMLDivElement;
  private readonly titleEl: HTMLDivElement;
  private readonly subtitleEl: HTMLDivElement;
  private readonly shiftBtn: HTMLButtonElement;
  private readonly hybridBtn: HTMLButtonElement;
  private readonly statusEl: HTMLDivElement;
  private readonly callbacks: FullCloudHudCallbacks;

  constructor(parent: HTMLElement, callbacks: FullCloudHudCallbacks) {
    this.callbacks = callbacks;

    this.root = document.createElement("div");
    this.root.className = "full-hud is-hidden";

    const topBar = document.createElement("div");
    topBar.className = "full-hud-top";

    const leftGroup = document.createElement("div");
    leftGroup.className = "full-hud-left";

    const backBtn = document.createElement("button");
    backBtn.type = "button";
    backBtn.className = "hud-btn";
    backBtn.textContent = "← Back to Set";
    backBtn.addEventListener("click", (event) => {
      event.stopPropagation();
      this.callbacks.onBack();
    });

    const titleWrap = document.createElement("div");
    titleWrap.className = "full-hud-title-wrap";

    this.titleEl = document.createElement("div");
    this.titleEl.className = "full-hud-title";

    this.subtitleEl = document.createElement("div");
    this.subtitleEl.className = "full-hud-subtitle";

    titleWrap.appendChild(this.titleEl);
    titleWrap.appendChild(this.subtitleEl);

    leftGroup.appendChild(backBtn);
    leftGroup.appendChild(titleWrap);

    const actions = document.createElement("div");
    actions.className = "full-hud-actions";

    const resetBtn = document.createElement("button");
    resetBtn.type = "button";
    resetBtn.className = "hud-btn";
    resetBtn.textContent = "Reset View (R)";
    resetBtn.addEventListener("click", (event) => {
      event.stopPropagation();
      this.callbacks.onResetView();
    });

    this.shiftBtn = document.createElement("button");
    this.shiftBtn.type = "button";
    this.shiftBtn.className = "hud-btn";
    this.shiftBtn.setAttribute("aria-pressed", "true");
    this.shiftBtn.textContent = "Living Shift: On";
    this.shiftBtn.addEventListener("click", (event) => {
      event.stopPropagation();
      this.callbacks.onToggleLivingShift();
    });

    // Reserved architectural slot for future Hybrid 3D (.glb / splat) viewer.
    this.hybridBtn = document.createElement("button");
    this.hybridBtn.type = "button";
    this.hybridBtn.className = "hud-btn is-disabled-slot is-hidden";
    this.hybridBtn.disabled = true;
    this.hybridBtn.title = "Hybrid 3D view is reserved for a future release";
    this.hybridBtn.textContent = "Hybrid 3D";

    actions.appendChild(resetBtn);
    actions.appendChild(this.shiftBtn);
    actions.appendChild(this.hybridBtn);

    topBar.appendChild(leftGroup);
    topBar.appendChild(actions);

    this.statusEl = document.createElement("div");
    this.statusEl.className = "full-hud-status is-hidden";

    const hint = document.createElement("div");
    hint.className = "interaction-hint";
    hint.textContent =
      "Drag to orbit · Right-drag or Shift+drag to pan · Scroll to zoom · R reset · Esc back";

    this.root.appendChild(topBar);
    this.root.appendChild(this.statusEl);
    this.root.appendChild(hint);
    parent.appendChild(this.root);
  }

  applyState(state: FullCloudHudState): void {
    const show = state.visible && state.opacity > 0.01 && state.photo !== null;
    this.root.classList.toggle("is-hidden", !show);
    if (!show || !state.photo) {
      return;
    }

    this.root.style.opacity = state.opacity.toFixed(3);
    this.titleEl.textContent = state.photo.title;
    this.subtitleEl.textContent = state.place?.name ?? "";

    this.shiftBtn.setAttribute(
      "aria-pressed",
      state.livingShiftEnabled ? "true" : "false",
    );
    this.shiftBtn.classList.toggle("is-active", state.livingShiftEnabled);
    this.shiftBtn.textContent = state.livingShiftEnabled
      ? "Living Shift: On"
      : "Living Shift: Off";

    // Only expose the reserved Hybrid 3D hook when metadata is present.
    this.hybridBtn.classList.toggle("is-hidden", state.photo.hybrid === null);

    if (state.error) {
      this.statusEl.classList.remove("is-hidden", "is-loading");
      this.statusEl.classList.add("is-error");
      this.statusEl.textContent = state.error;
    } else if (state.loading) {
      this.statusEl.classList.remove("is-hidden", "is-error");
      this.statusEl.classList.add("is-loading");
      this.statusEl.textContent = "Loading full 3D point cloud…";
    } else {
      this.statusEl.classList.add("is-hidden");
      this.statusEl.classList.remove("is-loading", "is-error");
    }
  }

  dispose(): void {
    this.root.remove();
  }
}
