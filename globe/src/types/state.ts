import type { Manifest } from "./manifest";

export type AppLevel = "globe" | "container" | "full";

export type TransitionPhase =
  | "globe"
  | "opening_container"
  | "container"
  | "closing_container"
  | "opening_full"
  | "full"
  | "closing_full";

export type FinalePhase =
  | "hold_full"
  | "collapse_to_container"
  | "container_hold"
  | "merge_to_pin"
  | "outro_spin";

export interface FinaleDurations {
  holdFullSec: number;
  collapseToContainerSec: number;
  containerHoldSec: number;
  mergeToPinSec: number;
  outroSpinSec: number;
}

export interface DirectorConfig {
  placeId: string;
  photoId: string;
  width: number;
  height: number;
  matchPhotoAspect: boolean;
  fps: 24 | 30 | 60;
  bitrateMbps: number;
  bridgeFromBlack: boolean;
  showTitleInContainer: boolean;
  showArcs: boolean;
  durations: FinaleDurations;
}

export interface SceneEvalState {
  level: AppLevel;
  phase: TransitionPhase | FinalePhase;
  timeSec: number;
  backdropBlend: number;
  bgHex: string;
  hideChrome: boolean;
  earthVisible: boolean;
  earthFrozen: boolean;
  earthDimFactor: number;
  globeRotLatDeg: number;
  globeRotLonDeg: number;
  globeDistance: number;
  containerAnchorDistance?: number;
  showArcs: boolean;
  showBeacons: boolean;
  containerVisible: boolean;
  containerOpacity: number;
  mergeProgress: number;
  collapseProgress: number;
  fullVisible: boolean;
  fullOpacity: number;
  livingShiftEnabled: boolean;
  impactRippleActive: boolean;
  activePlaceId: string | null;
  activePhotoId: string | null;
  cameraArcDeg: number;
}

export interface DirectorHost {
  preloadPlaceForDirector(placeId: string, photoId: string): Promise<void>;
  renderAtEvalState(
    state: SceneEvalState,
    width?: number,
    height?: number,
  ): void;
  getCanvas(): HTMLCanvasElement;
  restoreInteractiveViewport(): void;
  pauseInteractiveLoop(paused: boolean): void;
  getManifest(): Manifest;
}
