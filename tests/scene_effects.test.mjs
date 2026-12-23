import assert from "node:assert/strict";
import test from "node:test";
import {
  cvToGltfPosition,
  evalLightFactor,
  gltfToCvPosition,
} from "../frontend/src/engines/lightFx.js";
import { dualPhaseWeights } from "../frontend/src/engines/waterFx.js";

test("evalLightFactor loops seamlessly at t=0 and t=T for all presets", () => {
  const presets = [
    "lantern_flicker",
    "headlight_flare",
    "taillight_glow",
    "streetlight_shimmer",
    "traffic_blink",
    "steady",
  ];
  for (const preset of presets) {
    const light = {
      id: `l_${preset}`,
      preset,
      intensity: 1.2,
      amplitude: 0.25,
      speed: 2,
      phase: 0.9,
      enabled: true,
    };
    const a = evalLightFactor(light, 0, 4.0);
    const b = evalLightFactor(light, 4.0, 4.0);
    assert.ok(
      Math.abs(a - b) < 1e-6,
      `${preset}: t=0 (${a}) != t=T (${b})`,
    );
    assert.equal(evalLightFactor({ ...light, enabled: false }, 1.0, 4.0), 0);
  }
});

test("cvToGltfPosition and gltfToCvPosition are exact inverses", () => {
  const cv = [3.5, -2.25, 41.75];
  const gltf = cvToGltfPosition(cv);
  assert.deepEqual(gltf, [3.5, 2.25, -41.75]);
  assert.deepEqual(gltfToCvPosition(gltf), cv);
});

test("dualPhaseWeights sums to 1.0 across full loop period", () => {
  const T = 4.0;
  for (let i = 0; i <= 20; i += 1) {
    const t = (i / 20) * T;
    const { wA, wB } = dualPhaseWeights(t, T, 1);
    assert.ok(
      Math.abs(wA + wB - 1.0) < 1e-6,
      `t=${t}: wA (${wA}) + wB (${wB}) != 1.0`,
    );
  }
  const start = dualPhaseWeights(0, T, 2);
  const end = dualPhaseWeights(T, T, 2);
  assert.ok(Math.abs(start.phiA - end.phiA) < 1e-6);
  assert.ok(Math.abs(start.wA - end.wA) < 1e-6);
});
