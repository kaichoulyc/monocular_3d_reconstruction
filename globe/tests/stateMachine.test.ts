import * as THREE from "three";
import { describe, expect, it } from "vitest";
import {
  CONTAINER_CLOSE_DURATION_SEC,
  CONTAINER_CLOSE_FADE_END_FRAC,
  getFullCloudKey,
  HURRICANE_START_FRAC,
  TransitionController,
} from "../src/scene/GlobeApp";
import type { ClusterMarker } from "../src/scene/Clustering";
import { deoverlapMarkers } from "../src/ui/BeaconOverlay";

function makePlaceMarker(
  id: string,
  label: string,
  screenX: number,
  screenY: number,
): ClusterMarker {
  return {
    id,
    kind: "place",
    label,
    region: "Japan",
    count: 1,
    screenX,
    screenY,
    opacity: 1,
    places: [
      {
        id,
        name: label,
        region: "Japan",
        lat: 35.0,
        lon: 135.7,
        photos: [],
      },
    ],
    anchor: new THREE.Vector3(0, 0, 1),
  };
}

describe("TransitionController", () => {
  it("opens a place container, freezing and dimming the globe once settled", () => {
    const controller = new TransitionController();
    const initial = controller.getSnapshot();
    expect(initial.level).toBe("globe");
    expect(initial.phase).toBe("globe");
    expect(initial.earthVisible).toBe(true);
    expect(initial.earthFrozen).toBe(false);
    expect(initial.earthDimFactor).toBe(0);
    expect(initial.showBeacons).toBe(true);

    expect(controller.openPlace("kyoto-gion")).toBe(true);
    const mid = controller.step(0.45).snapshot;
    expect(mid.level).toBe("container");
    expect(mid.phase).toBe("opening_container");
    expect(mid.containerVisible).toBe(true);
    expect(mid.earthDimFactor).toBeGreaterThan(0);
    expect(mid.earthDimFactor).toBeLessThan(0.35);

    const settled = controller.step(0.55).snapshot;
    expect(settled.phase).toBe("container");
    expect(settled.activePlaceId).toBe("kyoto-gion");
    expect(settled.earthVisible).toBe(true);
    expect(settled.earthFrozen).toBe(true);
    expect(settled.earthDimFactor).toBeCloseTo(0.35, 5);
    expect(settled.containerVisible).toBe(true);
    expect(settled.containerOpacity).toBe(1);
    expect(settled.showBeacons).toBe(false);
  });

  it("opens a full photo cloud, hiding and skipping earth and container", () => {
    const controller = new TransitionController();
    controller.openPlace("kyoto-gion");
    controller.step(1.0);

    expect(controller.openPhoto("dsc_01")).toBe(true);
    const mid = controller.step(0.5).snapshot;
    expect(mid.phase).toBe("opening_full");
    expect(mid.fullVisible).toBe(true);
    expect(mid.collapseProgress).toBeGreaterThan(0);
    expect(mid.collapseProgress).toBeLessThan(1);

    const settled = controller.step(0.6).snapshot;
    expect(settled.level).toBe("full");
    expect(settled.phase).toBe("full");
    expect(settled.activePhotoId).toBe("dsc_01");
    expect(settled.earthVisible).toBe(false);
    expect(settled.earthFrozen).toBe(true);
    expect(settled.containerVisible).toBe(false);
    expect(settled.fullVisible).toBe(true);
    expect(settled.fullOpacity).toBe(1);
    expect(settled.collapseProgress).toBe(0);
  });

  it("closes Level 3 cleanly back to container with frozen dimmed globe", () => {
    const controller = new TransitionController();
    controller.openPlace("kyoto-gion");
    controller.step(1.0);
    controller.openPhoto("dsc_01");
    controller.step(1.2);

    expect(controller.closeFull()).toBe(true);
    const mid = controller.step(0.45).snapshot;
    expect(mid.phase).toBe("closing_full");
    expect(mid.earthVisible).toBe(true);
    expect(mid.earthFrozen).toBe(true);
    expect(mid.containerVisible).toBe(true);
    expect(mid.fullVisible).toBe(true);

    const settled = controller.step(0.6).snapshot;
    expect(settled.level).toBe("container");
    expect(settled.phase).toBe("container");
    expect(settled.activePlaceId).toBe("kyoto-gion");
    expect(settled.activePhotoId).toBeNull();
    expect(settled.earthVisible).toBe(true);
    expect(settled.earthFrozen).toBe(true);
    expect(settled.earthDimFactor).toBeCloseTo(0.35, 5);
    expect(settled.containerVisible).toBe(true);
    expect(settled.containerOpacity).toBe(1);
    expect(settled.fullVisible).toBe(false);
  });

  it("closes Level 2 in two beats (fade container, hold clouds, hurricane spiral) and fires ripple once", () => {
    expect(CONTAINER_CLOSE_FADE_END_FRAC).toBeLessThan(HURRICANE_START_FRAC);
    const controller = new TransitionController();
    controller.openPlace("kyoto-gion");
    controller.step(1.0);

    expect(controller.closeContainer()).toBe(true);
    // Beat 1: container border/backdrop fully gone while mini clouds remain in place.
    const beat1 = controller.step(CONTAINER_CLOSE_DURATION_SEC * 0.17);
    expect(beat1.snapshot.phase).toBe("closing_container");
    expect(beat1.snapshot.earthFrozen).toBe(false);
    expect(beat1.snapshot.containerVisible).toBe(true);
    expect(beat1.snapshot.containerOpacity).toBe(0);
    expect(beat1.snapshot.mergeProgress).toBe(0);
    expect(beat1.impactRipplePlaceId).toBeNull();

    // Beat 2: hurricane spiral begins from anchored positions.
    const early = controller.step(CONTAINER_CLOSE_DURATION_SEC * 0.23);
    expect(early.snapshot.mergeProgress).toBeGreaterThan(0);
    expect(early.snapshot.mergeProgress).toBeLessThan(0.92);
    expect(early.impactRipplePlaceId).toBeNull();

    // Advance just before impact threshold (mergeProgress = 0.90 < 0.92).
    const preImpact = controller.step(CONTAINER_CLOSE_DURATION_SEC * 0.52);
    expect(preImpact.snapshot.mergeProgress).toBeLessThan(0.92);
    expect(preImpact.impactRipplePlaceId).toBeNull();

    // Cross >= 0.92 threshold (mergeProgress = 0.9375): ripple fires once.
    const impact = controller.step(CONTAINER_CLOSE_DURATION_SEC * 0.03);
    expect(impact.snapshot.mergeProgress).toBeGreaterThanOrEqual(0.92);
    expect(impact.impactRipplePlaceId).toBe("kyoto-gion");

    // Subsequent step still in closing_container must not double-fire.
    const postImpact = controller.step(CONTAINER_CLOSE_DURATION_SEC * 0.02);
    expect(postImpact.impactRipplePlaceId).toBeNull();

    // Finish closing back to globe.
    const settled = controller.step(0.3);
    expect(settled.impactRipplePlaceId).toBeNull();
    expect(settled.snapshot.level).toBe("globe");
    expect(settled.snapshot.phase).toBe("globe");
    expect(settled.snapshot.activePlaceId).toBeNull();
    expect(settled.snapshot.earthVisible).toBe(true);
    expect(settled.snapshot.earthFrozen).toBe(false);
    expect(settled.snapshot.earthDimFactor).toBe(0);
    expect(settled.snapshot.containerVisible).toBe(false);
    expect(settled.snapshot.mergeProgress).toBe(0);
    expect(settled.snapshot.showBeacons).toBe(true);
  });

  it("fires impact ripple once even if a single large step finishes close", () => {
    const controller = new TransitionController();
    controller.openPlace("tokyo-shinjuku");
    controller.step(2.0);
    controller.closeContainer();

    const done = controller.step(5.0);
    expect(done.impactRipplePlaceId).toBe("tokyo-shinjuku");
    expect(done.snapshot.phase).toBe("globe");
    expect(controller.step(0.1).impactRipplePlaceId).toBeNull();
  });

  it("rejects invalid transitions for the current phase", () => {
    const controller = new TransitionController();
    expect(controller.openPhoto("dsc_01")).toBe(false);
    expect(controller.closeFull()).toBe(false);
    expect(controller.closeContainer()).toBe(false);

    controller.openPlace("kyoto-gion");
    controller.step(1.0);
    expect(controller.openPlace("tokyo-shinjuku")).toBe(false);
    expect(controller.closeFull()).toBe(false);
  });

  it("jumps directly to globe when canceling an unloaded opening_container", () => {
    const controller = new TransitionController();
    controller.openPlace("kyoto-gion");
    controller.step(0.2);
    expect(controller.getPhase()).toBe("opening_container");

    expect(controller.closeContainer(false)).toBe(true);
    const snap = controller.getSnapshot();
    expect(snap.phase).toBe("globe");
    expect(snap.level).toBe("globe");
    expect(snap.activePlaceId).toBeNull();
    expect(snap.containerVisible).toBe(false);
    expect(controller.step(1.0).impactRipplePlaceId).toBeNull();
  });

  it("resetToGlobe clears container and full state immediately", () => {
    const controller = new TransitionController();
    controller.openPlace("kyoto-gion");
    controller.step(1.0);
    controller.openPhoto("dsc_01");
    controller.step(1.2);
    expect(controller.getPhase()).toBe("full");

    controller.resetToGlobe();
    const snap = controller.getSnapshot();
    expect(snap.phase).toBe("globe");
    expect(snap.activePlaceId).toBeNull();
    expect(snap.activePhotoId).toBeNull();
    expect(snap.showBeacons).toBe(true);
  });

  it("getFullCloudKey avoids collisions across places sharing photo.id", () => {
    const a = {
      id: "photo_01",
      title: "Kyoto 1",
      width: 1024,
      height: 768,
      focal_px: 900,
      mini_cloud: "places/kyoto/p1_mini.glp1",
      full_cloud: "places/kyoto/p1_full.glp1",
      hybrid: null,
    };
    const b = {
      ...a,
      title: "Osaka 1",
      mini_cloud: "places/osaka/p1_mini.glp1",
      full_cloud: "places/osaka/p1_full.glp1",
    };
    expect(getFullCloudKey(a)).toBe("places/kyoto/p1_full.glp1");
    expect(getFullCloudKey(b)).toBe("places/osaka/p1_full.glp1");
    expect(getFullCloudKey(a)).not.toBe(getFullCloudKey(b));
  });
});

describe("deoverlapMarkers", () => {
  it("separates closely spaced same-city pills while keeping them inside viewport", () => {
    const markers = [
      makePlaceMarker("kyoto-gion", "Kyoto — Gion", 400, 300),
      makePlaceMarker("kyoto-arashiyama", "Kyoto — Arashiyama", 404, 302),
    ];

    const placed = deoverlapMarkers(markers, { width: 800, height: 600 });
    expect(placed).toHaveLength(2);
    const dx = Math.abs(placed[0].x - placed[1].x);
    const dy = Math.abs(placed[0].y - placed[1].y);
    expect(dy >= 28 || dx >= 120).toBe(true);
    for (const item of placed) {
      expect(item.x).toBeGreaterThanOrEqual(16 + item.halfW);
      expect(item.x).toBeLessThanOrEqual(800 - 16 - item.halfW);
      expect(item.y).toBeGreaterThanOrEqual(16 + item.halfH);
      expect(item.y).toBeLessThanOrEqual(600 - 16 - item.halfH);
    }
  });

  it("clamps edge pills by their half-width and half-height so they never clip", () => {
    const markers = [
      makePlaceMarker("left-edge", "Reykjavik — Hallgrimskirkja", 4, 3),
      makePlaceMarker("right-edge", "Tokyo — Shibuya Crossing", 798, 597),
    ];

    const placed = deoverlapMarkers(markers, { width: 800, height: 600 });
    expect(placed).toHaveLength(2);
    for (const item of placed) {
      expect(item.x).toBeGreaterThanOrEqual(16 + item.halfW);
      expect(item.x).toBeLessThanOrEqual(800 - 16 - item.halfW);
      expect(item.y).toBeGreaterThanOrEqual(16 + item.halfH);
      expect(item.y).toBeLessThanOrEqual(600 - 16 - item.halfH);
    }

    const tiny = deoverlapMarkers(
      [makePlaceMarker("tiny-vp", "San Francisco — Golden Gate", 5, 5)],
      { width: 80, height: 40 },
    );
    expect(tiny[0].x).toBeCloseTo(40, 5);
    expect(tiny[0].y).toBeCloseTo(20, 5);
  });
});
