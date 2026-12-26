import type { GridSlot } from "../scene/ContainerLayer";
import type { PhotoEntry, PlaceEntry } from "../types/manifest";

export interface ContainerOverlayCallbacks {
  onClose: () => void;
  onHoverPhoto: (
    index: number,
    photo: PhotoEntry | null,
    localX: number,
    localY: number,
  ) => void;
  onSelectPhoto: (index: number, photo: PhotoEntry) => void;
}

export interface ContainerOverlayState {
  visible: boolean;
  opacity: number;
  place: PlaceEntry | null;
  slots: readonly GridSlot[];
  interactive: boolean;
  showTitleOnly: boolean;
  loading: boolean;
  error: string | null;
}

function clampSigned(value: number): number {
  return Math.max(-1, Math.min(1, value));
}

export class ContainerOverlay {
  private readonly root: HTMLDivElement;
  private readonly glassFrame: HTMLDivElement;
  private readonly header: HTMLDivElement;
  private readonly titleEl: HTMLHeadingElement;
  private readonly metaEl: HTMLParagraphElement;
  private readonly closeBtn: HTMLButtonElement;
  private readonly cellsLayer: HTMLDivElement;
  private readonly statusEl: HTMLDivElement;
  private readonly hoverCaption: HTMLDivElement;
  private readonly callbacks: ContainerOverlayCallbacks;

  private lastSlotsSignature = "";
  private activePlace: PlaceEntry | null = null;
  private hoveredIndex = -1;

  constructor(parent: HTMLElement, callbacks: ContainerOverlayCallbacks) {
    this.callbacks = callbacks;

    this.root = document.createElement("div");
    this.root.className = "container-overlay is-hidden";

    this.glassFrame = document.createElement("div");
    this.glassFrame.className = "container-glass";

    this.header = document.createElement("div");
    this.header.className = "container-header";

    const headingGroup = document.createElement("div");
    headingGroup.className = "container-heading";

    this.titleEl = document.createElement("h2");
    this.titleEl.className = "container-title";

    this.metaEl = document.createElement("p");
    this.metaEl.className = "container-meta";

    headingGroup.appendChild(this.titleEl);
    headingGroup.appendChild(this.metaEl);

    this.closeBtn = document.createElement("button");
    this.closeBtn.type = "button";
    this.closeBtn.className = "container-close";
    this.closeBtn.setAttribute("aria-label", "Close location");
    this.closeBtn.textContent = "×";
    this.closeBtn.addEventListener("click", (event) => {
      event.stopPropagation();
      this.callbacks.onClose();
    });

    this.header.appendChild(headingGroup);
    this.header.appendChild(this.closeBtn);

    this.statusEl = document.createElement("div");
    this.statusEl.className = "container-status is-hidden";

    this.cellsLayer = document.createElement("div");
    this.cellsLayer.className = "container-cells";

    this.hoverCaption = document.createElement("div");
    this.hoverCaption.className = "container-hover-caption is-hidden";

    this.glassFrame.appendChild(this.header);
    this.glassFrame.appendChild(this.statusEl);
    this.glassFrame.appendChild(this.hoverCaption);

    this.root.appendChild(this.glassFrame);
    this.root.appendChild(this.cellsLayer);
    parent.appendChild(this.root);
  }

  applyState(state: ContainerOverlayState): void {
    const show = state.visible && state.opacity > 0.01 && state.place !== null;
    this.root.classList.toggle("is-hidden", !show);
    if (!show || !state.place) {
      this.clearHover();
      return;
    }

    if (state.showTitleOnly || !state.interactive) {
      this.clearHover();
    }

    this.activePlace = state.place;
    this.root.style.opacity = state.opacity.toFixed(3);
    this.root.classList.toggle("is-noninteractive", !state.interactive);
    this.root.classList.toggle("is-title-only", state.showTitleOnly);

    const countLabel =
      state.place.photos.length === 1
        ? "1 scene"
        : `${state.place.photos.length} scenes`;
    const metaText = state.place.description
      ? `${state.place.region} · ${countLabel} — ${state.place.description}`
      : `${state.place.region} · ${countLabel}`;

    if (this.titleEl.textContent !== state.place.name) {
      this.titleEl.textContent = state.place.name;
    }
    if (this.metaEl.textContent !== metaText) {
      this.metaEl.textContent = metaText;
    }

    this.closeBtn.style.display = state.showTitleOnly ? "none" : "";
    this.metaEl.style.display = state.showTitleOnly ? "none" : "";

    this.updateFrameBounds(state.slots);
    this.updateStatus(state.loading, state.error, state.showTitleOnly);

    const signature = `${state.place.id}:${state.slots.length}:${state.slots
      .map(
        (s) =>
          `${s.ndcX.toFixed(3)},${s.ndcY.toFixed(3)},${s.widthNdc.toFixed(3)},${s.heightNdc.toFixed(3)}`,
      )
      .join("|")}:${state.interactive ? 1 : 0}`;

    if (signature !== this.lastSlotsSignature) {
      this.lastSlotsSignature = signature;
      this.rebuildCells(state.place, state.slots, state.interactive);
    }
  }

  dispose(): void {
    this.root.remove();
  }

  private updateFrameBounds(slots: readonly GridSlot[]): void {
    if (slots.length === 0) {
      this.glassFrame.style.left = "8%";
      this.glassFrame.style.top = "9%";
      this.glassFrame.style.width = "84%";
      this.glassFrame.style.height = "82%";
      return;
    }

    let minLeft = 100;
    let maxRight = 0;
    let minTop = 100;
    let maxBottom = 0;

    for (const slot of slots) {
      const leftPct = (slot.ndcX - slot.widthNdc * 0.5) * 50 + 50;
      const rightPct = (slot.ndcX + slot.widthNdc * 0.5) * 50 + 50;
      const topPct = 50 - (slot.ndcY + slot.heightNdc * 0.5) * 50;
      const bottomPct = 50 - (slot.ndcY - slot.heightNdc * 0.5) * 50;
      minLeft = Math.min(minLeft, leftPct);
      maxRight = Math.max(maxRight, rightPct);
      minTop = Math.min(minTop, topPct);
      maxBottom = Math.max(maxBottom, bottomPct);
    }

    const padX = 2.6;
    const padTop = 7.5;
    const padBottom = 4.2;

    const left = Math.max(2, minLeft - padX);
    const right = Math.min(98, maxRight + padX);
    const top = Math.max(2.5, minTop - padTop);
    const bottom = Math.min(97.5, maxBottom + padBottom);

    this.glassFrame.style.left = `${left.toFixed(2)}%`;
    this.glassFrame.style.top = `${top.toFixed(2)}%`;
    this.glassFrame.style.width = `${Math.max(20, right - left).toFixed(2)}%`;
    this.glassFrame.style.height = `${Math.max(20, bottom - top).toFixed(2)}%`;
  }

  private updateStatus(
    loading: boolean,
    error: string | null,
    hideChrome: boolean,
  ): void {
    if (hideChrome) {
      this.statusEl.classList.add("is-hidden");
      return;
    }
    if (error) {
      this.statusEl.classList.remove("is-hidden", "is-loading");
      this.statusEl.classList.add("is-error");
      this.statusEl.textContent = error;
      return;
    }
    if (loading) {
      this.statusEl.classList.remove("is-hidden", "is-error");
      this.statusEl.classList.add("is-loading");
      this.statusEl.textContent = "Loading miniature 3D point clouds…";
      return;
    }
    this.statusEl.classList.add("is-hidden");
    this.statusEl.classList.remove("is-loading", "is-error");
  }

  private rebuildCells(
    place: PlaceEntry,
    slots: readonly GridSlot[],
    interactive: boolean,
  ): void {
    const fragment = document.createDocumentFragment();

    for (const slot of slots) {
      const photo = place.photos[slot.index];
      if (!photo) {
        continue;
      }

      const cell = document.createElement("button");
      cell.type = "button";
      cell.className = "container-cell";
      cell.dataset.photoIndex = String(slot.index);
      cell.setAttribute("aria-label", `Inspect ${photo.title} in 3D`);

      const leftPct = (slot.ndcX - slot.widthNdc * 0.5) * 50 + 50;
      const topPct = 50 - (slot.ndcY + slot.heightNdc * 0.5) * 50;
      const widthPct = slot.widthNdc * 50;
      const heightPct = slot.heightNdc * 50;

      cell.style.left = `${leftPct.toFixed(3)}%`;
      cell.style.top = `${topPct.toFixed(3)}%`;
      cell.style.width = `${widthPct.toFixed(3)}%`;
      cell.style.height = `${heightPct.toFixed(3)}%`;
      cell.style.pointerEvents = interactive ? "auto" : "none";

      if (interactive) {
        cell.addEventListener("pointermove", (event) => {
          const rect = cell.getBoundingClientRect();
          const localX = clampSigned(
            ((event.clientX - rect.left) / Math.max(rect.width, 1)) * 2 - 1,
          );
          const localY = clampSigned(
            ((event.clientY - rect.top) / Math.max(rect.height, 1)) * 2 - 1,
          );
          this.setHoveredCell(slot.index, photo);
          this.callbacks.onHoverPhoto(slot.index, photo, localX, localY);
        });

        cell.addEventListener("pointerenter", () => {
          this.setHoveredCell(slot.index, photo);
          this.callbacks.onHoverPhoto(slot.index, photo, 0, 0);
        });

        cell.addEventListener("pointerleave", () => {
          this.clearHover();
        });

        cell.addEventListener("focus", () => {
          this.setHoveredCell(slot.index, photo);
          this.callbacks.onHoverPhoto(slot.index, photo, 0, 0);
        });

        cell.addEventListener("blur", () => {
          this.clearHover();
        });

        cell.addEventListener("click", (event) => {
          event.stopPropagation();
          this.callbacks.onSelectPhoto(slot.index, photo);
        });
      }

      fragment.appendChild(cell);
    }

    this.cellsLayer.replaceChildren(fragment);
  }

  private setHoveredCell(index: number, photo: PhotoEntry): void {
    this.hoveredIndex = index;
    this.hoverCaption.textContent = photo.title;
    this.hoverCaption.classList.remove("is-hidden");
  }

  private clearHover(): void {
    if (this.hoveredIndex === -1 && this.hoverCaption.classList.contains("is-hidden")) {
      return;
    }
    this.hoveredIndex = -1;
    this.hoverCaption.classList.add("is-hidden");
    if (this.activePlace) {
      this.callbacks.onHoverPhoto(-1, null, 0, 0);
    }
  }
}
