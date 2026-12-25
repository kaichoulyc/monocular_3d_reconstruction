import assert from "node:assert/strict";
import test from "node:test";
import {
  computeBeamDirectionGltf,
  cvToGltfPosition,
  evalLightFactor,
  evalLightPhase,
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

test("computeBeamDirectionGltf aims headlights forward and streetlights down", () => {
  const hDefault = computeBeamDirectionGltf({
    kind: "headlight",
    preset: "headlight_flare",
  });
  const hLen = Math.hypot(hDefault[0], hDefault[1], hDefault[2]);
  assert.ok(Math.abs(hLen - 1.0) < 1e-6);
  assert.ok(hDefault[2] > 0.9, `expected +Z forward beam, got ${hDefault}`);
  assert.ok(hDefault[1] < 0, `expected slight downward tilt, got ${hDefault}`);

  const hRight = computeBeamDirectionGltf({
    kind: "headlight",
    cone_yaw_deg: 90,
  });
  assert.ok(hRight[0] > 0.9, `expected +X yawed beam, got ${hRight}`);
  assert.ok(Math.abs(hRight[2]) < 0.05);

  const sDefault = computeBeamDirectionGltf({
    kind: "streetlight",
    preset: "streetlight_shimmer",
  });
  assert.ok(sDefault[1] < -0.99, `expected -Y downward beam, got ${sDefault}`);
});

test("evalLightPhase is strictly 2*PI periodic at t=0 and t=T", () => {
  const T = 6.0;
  for (const speed of [1, 2, 3, 4]) {
    const light = { speed, phase: 0.73 };
    const p0 = evalLightPhase(light, 0, T);
    const pT = evalLightPhase(light, T, T);
    assert.ok(Math.abs(Math.sin(p0) - Math.sin(pT)) < 1e-6);
    assert.ok(Math.abs(Math.cos(p0) - Math.cos(pT)) < 1e-6);
  }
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
