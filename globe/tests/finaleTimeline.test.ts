import { describe, expect, it } from "vitest";
import {
  DEFAULT_FINALE_DURATIONS,
  evaluateFinaleState,
  getTotalFinaleDuration,
  resolveExportDims,
} from "../src/video/FinaleTimeline";
import { selectH264CodecCandidates } from "../src/video/VideoExporter";

describe("FinaleTimeline", () => {
  it("evaluates t = 0 as black-backdrop hold_full with chrome hidden and zero camera/shift drift", () => {
    const state = evaluateFinaleState(0, DEFAULT_FINALE_DURATIONS, {
      livingShiftEnabled: true,
      cameraArcDeg: 5,
    });

    expect(state.phase).toBe("hold_full");
    expect(state.level).toBe("full");
    expect(state.fullVisible).toBe(true);
    expect(state.fullOpacity).toBe(1);
    expect(state.earthVisible).toBe(false);
    expect(state.containerVisible).toBe(false);
    expect(state.backdropBlend).toBe(0);
    expect(state.bgHex.toLowerCase()).toBe("#000000");
    expect(state.hideChrome).toBe(true);
    expect(state.livingShiftEnabled).toBe(false);
    expect(state.cameraArcDeg).toBe(0);
    expect(state.impactRippleActive).toBe(false);
  });

  it("bridges backdrop smoothly from #000000 to #08080a during collapse_to_container", () => {
    const midCollapseTime =
      DEFAULT_FINALE_DURATIONS.holdFullSec +
      DEFAULT_FINALE_DURATIONS.collapseToContainerSec * 0.5;
    const state = evaluateFinaleState(midCollapseTime, DEFAULT_FINALE_DURATIONS);

    expect(state.phase).toBe("collapse_to_container");
    expect(state.backdropBlend).toBeGreaterThan(0);
    expect(state.backdropBlend).toBeLessThan(1);
    expect(state.bgHex.toLowerCase()).not.toBe("#000000");
    expect(state.bgHex.toLowerCase()).not.toBe("#08080a");
    expect(state.collapseProgress).toBeGreaterThan(0);
    expect(state.collapseProgress).toBeLessThan(1);
    expect(state.hideChrome).toBe(true);
  });

  it("keeps earth dimmed at collapse_to_container start instead of popping bright", () => {
    const collapseStart = evaluateFinaleState(
      DEFAULT_FINALE_DURATIONS.holdFullSec,
      DEFAULT_FINALE_DURATIONS,
    );
    const collapseEnd = evaluateFinaleState(
      DEFAULT_FINALE_DURATIONS.holdFullSec +
        DEFAULT_FINALE_DURATIONS.collapseToContainerSec,
      DEFAULT_FINALE_DURATIONS,
    );

    expect(collapseStart.phase).toBe("collapse_to_container");
    expect(collapseStart.earthDimFactor).toBeGreaterThanOrEqual(0.35);
    expect(collapseStart.earthDimFactor).toBeGreaterThanOrEqual(
      collapseEnd.earthDimFactor,
    );
    expect(collapseEnd.earthDimFactor).toBeCloseTo(0.35, 6);
  });

  it("evaluates midpoint of containerHoldSec with opaque container and frozen earth", () => {
    const midContainerHold =
      DEFAULT_FINALE_DURATIONS.holdFullSec +
      DEFAULT_FINALE_DURATIONS.collapseToContainerSec +
      DEFAULT_FINALE_DURATIONS.containerHoldSec * 0.5;
    const state = evaluateFinaleState(midContainerHold, DEFAULT_FINALE_DURATIONS);

    expect(state.phase).toBe("container_hold");
    expect(state.level).toBe("container");
    expect(state.containerVisible).toBe(true);
    expect(state.containerOpacity).toBe(1);
    expect(state.fullVisible).toBe(false);
    expect(state.mergeProgress).toBe(0);
    expect(state.earthVisible).toBe(true);
    expect(state.earthFrozen).toBe(true);
    expect(state.backdropBlend).toBe(1);
    expect(state.bgHex.toLowerCase()).toBe("#08080a");
  });

  it("holds clouds anchored with container faded during Beat 1 before hurricane spiral", () => {
    const mergeStart =
      DEFAULT_FINALE_DURATIONS.holdFullSec +
      DEFAULT_FINALE_DURATIONS.collapseToContainerSec +
      DEFAULT_FINALE_DURATIONS.containerHoldSec;
    const mergeDur = DEFAULT_FINALE_DURATIONS.mergeToPinSec;

    const beat1 = evaluateFinaleState(
      mergeStart + mergeDur * 0.17,
      DEFAULT_FINALE_DURATIONS,
      { startGlobeDistance: 2.65, endGlobeDistance: 3.55 },
    );
    expect(beat1.phase).toBe("merge_to_pin");
    expect(beat1.containerVisible).toBe(true);
    expect(beat1.containerOpacity).toBe(0);
    expect(beat1.mergeProgress).toBe(0);
    expect(beat1.globeDistance).toBeCloseTo(2.65, 6);
    expect(beat1.containerAnchorDistance).toBeCloseTo(2.65, 6);
    expect(beat1.impactRippleActive).toBe(false);
  });

  it("ramps mergeProgress monotonically 0 -> 1 and triggers impact ripple at convergence", () => {
    const mergeStart =
      DEFAULT_FINALE_DURATIONS.holdFullSec +
      DEFAULT_FINALE_DURATIONS.collapseToContainerSec +
      DEFAULT_FINALE_DURATIONS.containerHoldSec;
    const mergeDur = DEFAULT_FINALE_DURATIONS.mergeToPinSec;

    const samples = [0.2, 0.4, 0.6, 0.8, 0.93, 0.95, 0.999].map((f) =>
      evaluateFinaleState(mergeStart + mergeDur * f, DEFAULT_FINALE_DURATIONS),
    );

    for (const s of samples) {
      expect(s.phase).toBe("merge_to_pin");
      expect(s.containerVisible).toBe(true);
    }
    for (let i = 1; i < samples.length; i++) {
      expect(samples[i].mergeProgress).toBeGreaterThanOrEqual(
        samples[i - 1].mergeProgress,
      );
    }
    expect(samples[0].mergeProgress).toBeCloseTo(0, 6);
    expect(samples[4].impactRippleActive).toBe(false);
    expect(samples[5].impactRippleActive).toBe(true);
    expect(samples[6].mergeProgress).toBeCloseTo(1, 2);
    expect(samples[6].impactRippleActive).toBe(true);
  });

  it("evaluates t = totalDuration as rotating outro_spin globe with #08080a backdrop", () => {
    const total = getTotalFinaleDuration(DEFAULT_FINALE_DURATIONS);
    expect(total).toBeCloseTo(10.0, 6);

    const endState = evaluateFinaleState(total, DEFAULT_FINALE_DURATIONS, {
      targetLatDeg: 35.0,
      targetLonDeg: 135.7,
      showPlacePillOnGlobe: true,
    });

    expect(endState.phase).toBe("outro_spin");
    expect(endState.level).toBe("globe");
    expect(endState.earthVisible).toBe(true);
    expect(endState.earthFrozen).toBe(false);
    expect(endState.containerVisible).toBe(false);
    expect(endState.fullVisible).toBe(false);
    expect(endState.backdropBlend).toBe(1);
    expect(endState.bgHex.toLowerCase()).toBe("#08080a");
    expect(endState.showBeacons).toBe(true);

    const earlyOutro = evaluateFinaleState(
      total - DEFAULT_FINALE_DURATIONS.outroSpinSec * 0.9,
      DEFAULT_FINALE_DURATIONS,
      { targetLatDeg: 35.0, targetLonDeg: 135.7 },
    );
    expect(endState.globeRotLonDeg).not.toBeCloseTo(earlyOutro.globeRotLonDeg, 1);
  });

  it("resolveExportDims returns even positive integers for every preset including odd inputs", () => {
    expect(resolveExportDims("1080p", 1920, 1080)).toEqual({
      width: 1920,
      height: 1080,
    });
    expect(resolveExportDims("vertical", 1920, 1080)).toEqual({
      width: 1080,
      height: 1920,
    });
    expect(resolveExportDims("1440p", 1920, 1080)).toEqual({
      width: 2560,
      height: 1440,
    });
    expect(resolveExportDims("4k", 1920, 1080)).toEqual({
      width: 3840,
      height: 2160,
    });
    expect(resolveExportDims("match", 1921, 1081)).toEqual({
      width: 1920,
      height: 1080,
    });

    const oddCases = [
      [1, 1],
      [721, 1283],
      [3025, 4031],
      [0, -5],
    ];
    for (const [w, h] of oddCases) {
      const dims = resolveExportDims("match", w, h);
      expect(dims.width % 2).toBe(0);
      expect(dims.height % 2).toBe(0);
      expect(dims.width).toBeGreaterThanOrEqual(2);
      expect(dims.height).toBeGreaterThanOrEqual(2);
    }
  });

  it("selectH264CodecCandidates selects minimal sufficient H.264 level first with higher fallbacks", () => {
    expect(selectH264CodecCandidates(1920, 1080, 30)).toEqual([
      "avc1.640028",
      "avc1.64002a",
      "avc1.640033",
      "avc1.640034",
    ]);
    expect(selectH264CodecCandidates(1920, 1080, 60)).toEqual([
      "avc1.64002a",
      "avc1.640033",
      "avc1.640034",
    ]);
    expect(selectH264CodecCandidates(3840, 2160, 30)).toEqual([
      "avc1.640033",
      "avc1.640034",
    ]);
    expect(selectH264CodecCandidates(3840, 2160, 60)).toEqual(["avc1.640034"]);
  });
});
