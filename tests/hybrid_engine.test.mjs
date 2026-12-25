import assert from "node:assert/strict";
import test from "node:test";

import {
  appendCacheBust,
  computeFlyToCameraPose,
  computeFrontAnchoredZ,
  defaultSwayParams,
  filterHybridObjects,
  getAccentThreeHex,
  isDefaultWindType,
  isHangingSwayType,
  isLightPropType,
  isObjectWindEnabled,
  normalizeDisplayMode,
  normalizeObjectTypeKey,
  parsePromptList,
  parseStandaloneHybridParam,
  resolveActiveWindTypes,
  resolveHybridSceneUrl,
  summarizeObjectClasses,
  summarizePromptGroups,
} from "../frontend/src/engines/hybridHelpers.js";

test("getAccentThreeHex maps known accents and defaults to amber", () => {
  assert.equal(getAccentThreeHex("amber"), 0xf5a623);
  assert.equal(getAccentThreeHex("cyan"), 0x22d3ee);
  assert.equal(getAccentThreeHex("mint"), 0x34d399);
  assert.equal(getAccentThreeHex("vermilion"), 0xff5522);
  assert.equal(getAccentThreeHex("unknown"), 0xf5a623);
});

test("resolveHybridSceneUrl handles direct and query URLs", () => {
  assert.equal(
    resolveHybridSceneUrl({
      hybrid_scene_url: "/api/jobs/abc/hybrid/scene.json",
      hybrid_url: "/?hybrid=/other/scene.json",
    }),
    "/api/jobs/abc/hybrid/scene.json",
  );
  assert.equal(
    resolveHybridSceneUrl({
      hybrid_url: "/?hybrid=/api/autosaves/foo/hybrid/scene.json",
    }),
    "/api/autosaves/foo/hybrid/scene.json",
  );
  assert.equal(
    resolveHybridSceneUrl({
      hybrid_url: "/hybrid.html?scene=/scene/scene.json",
    }),
    "/scene/scene.json",
  );
  assert.equal(resolveHybridSceneUrl({}), null);
});

test("parseStandaloneHybridParam extracts hybrid or scene query parameter", () => {
  assert.equal(
    parseStandaloneHybridParam("?hybrid=%2Fscene%2Fscene.json"),
    "/scene/scene.json",
  );
  assert.equal(
    parseStandaloneHybridParam("?scene=/api/jobs/1/hybrid/scene.json"),
    "/api/jobs/1/hybrid/scene.json",
  );
  assert.equal(parseStandaloneHybridParam("?autosave=abc"), null);
  assert.equal(parseStandaloneHybridParam(""), null);
});

test("computeFrontAnchoredZ anchors the front bumper during stretching", () => {
  assert.equal(computeFrontAnchoredZ(-10, 1.0), 0);
  assert.equal(computeFrontAnchoredZ(-10, 1.5), 5);
  assert.equal(computeFrontAnchoredZ(4, 0.5), 2);
});

test("computeFlyToCameraPose frames object from elevated front 3/4 view", () => {
  const pose = computeFlyToCameraPose([-1, 0, -22], [1, 2, -18], 45);
  assert.deepEqual(pose.target, [0, 1, -20]);
  assert.ok(pose.position[2] > pose.target[2], "camera should be on +Z front side");
  assert.ok(pose.position[1] > pose.target[1], "camera should be elevated");
  const dist = Math.hypot(
    pose.position[0] - pose.target[0],
    pose.position[1] - pose.target[1],
    pose.position[2] - pose.target[2],
  );
  assert.ok(dist > 4, `expected reasonable inspection distance, got ${dist}`);
});

test("summarizeObjectClasses and filterHybridObjects work reliably", () => {
  const objects = [
    { id: "car_01", label: "car", depth_m: 12.4 },
    { id: "bus_01", label: "bus", depth_m: 24.1 },
    { id: "car_02", label: "car", depth_m: 18.8 },
    { id: "truck_01", label: "truck", depth_m: 30.2 },
  ];
  assert.deepEqual(summarizeObjectClasses(objects), [
    { label: "car", count: 2 },
    { label: "bus", count: 1 },
    { label: "truck", count: 1 },
  ]);
  assert.deepEqual(
    filterHybridObjects(objects, { classFilter: "car" }).map((o) => o.id),
    ["car_01", "car_02"],
  );
  assert.deepEqual(
    filterHybridObjects(objects, { query: "02" }).map((o) => o.id),
    ["car_02"],
  );
  assert.deepEqual(
    filterHybridObjects(objects, { query: "BUS", classFilter: "car" }),
    [],
  );
});

test("normalizeDisplayMode falls back cleanly when splat is missing", () => {
  assert.equal(normalizeDisplayMode("splat", false), "mesh");
  assert.equal(normalizeDisplayMode("splat", true), "splat");
  assert.equal(normalizeDisplayMode("off", false), "off");
  assert.equal(normalizeDisplayMode("invalid", true), "mesh");
});

test("parsePromptList splits commas/newlines and deduplicates case-insensitively", () => {
  assert.deepEqual(parsePromptList("Lantern, bench\nlantern, Vending Machine "), [
    "Lantern",
    "bench",
    "Vending Machine",
  ]);
  assert.deepEqual(parsePromptList(["Red Lantern, bench", "red lantern"]), [
    "Red Lantern",
    "bench",
  ]);
  assert.deepEqual(parsePromptList(""), []);
});

test("summarizePromptGroups groups prompt-sourced items and ignores cars", () => {
  const objects = [
    { id: "obj_00_car", label: "car", source: "auto", display: "mesh" },
    {
      id: "prop_bench_000",
      label: "bench",
      prompt: "bench",
      source: "prompt",
      reconMode: "unique",
      display: "mesh",
      cutoutApplied: true,
    },
    {
      id: "prop_bench_001",
      label: "bench",
      prompt: "bench",
      source: "prompt",
      reconMode: "unique",
      display: "off",
      cutoutApplied: false,
    },
    {
      id: "prop_lantern_000",
      label: "red paper lantern",
      prompt: "red paper lantern",
      source: "prompt",
      isInstance: true,
      reconMode: "instanced",
      display: "mesh",
      cutoutApplied: false,
    },
  ];
  assert.deepEqual(summarizePromptGroups(objects), [
    {
      key: "bench",
      label: "bench",
      total: 2,
      enabledCount: 1,
      cutoutCount: 1,
      reconMode: "unique",
    },
    {
      key: "red paper lantern",
      label: "red paper lantern",
      total: 1,
      enabledCount: 1,
      cutoutCount: 0,
      reconMode: "instanced",
    },
  ]);
});

test("appendCacheBust adds or appends version query parameter", () => {
  assert.equal(appendCacheBust("street_3dgs.ply", 3), "street_3dgs.ply?v=3");
  assert.equal(appendCacheBust("a.ply?foo=1", 4), "a.ply?foo=1&v=4");
  assert.equal(appendCacheBust("street_3dgs.ply", 0), "street_3dgs.ply");
  assert.equal(appendCacheBust("street_3dgs.ply", null), "street_3dgs.ply");
});

test("Three.js Object3D.clone strips userData material methods unless prepared after cloning", async () => {
  const THREE = await import("../frontend/node_modules/three/build/three.module.js");
  const root = new THREE.Group();
  const baseMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), baseMat);
  mesh.userData.unlitMat = baseMat.clone();
  root.add(mesh);

  // Confirm why preparing before clone breaks instance glow setup.
  const preClone = root.clone(true);
  assert.equal(typeof preClone.children[0].userData.unlitMat.clone, "undefined");

  // Preparing after clone keeps genuine independent THREE.Material instances.
  const rawRoot = new THREE.Group();
  rawRoot.add(new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), baseMat));
  const clone = rawRoot.clone(true);
  const clonedMesh = clone.children[0];
  clonedMesh.userData.unlitMat = clonedMesh.material.clone();
  clonedMesh.userData.litMat = new THREE.MeshStandardMaterial({ color: 0xffffff });
  assert.equal(typeof clonedMesh.userData.unlitMat.color.multiplyScalar, "function");
  assert.notEqual(clonedMesh.userData.unlitMat, baseMat);
});

test("wind classification and object-type filtering helpers behave consistently", () => {
  assert.equal(normalizeObjectTypeKey({ label: "Red Paper Lantern" }), "red paper lantern");
  assert.equal(normalizeObjectTypeKey({ prompt: "Palm Tree" }), "palm tree");
  assert.equal(isHangingSwayType("red paper lantern"), true);
  assert.equal(isHangingSwayType("tree"), false);
  assert.equal(isDefaultWindType("red paper lantern"), true);
  assert.equal(isDefaultWindType("palm tree"), true);
  assert.equal(isDefaultWindType("car"), false);
  assert.equal(isLightPropType("red paper lantern"), true);
  assert.equal(isLightPropType("tree"), false);

  const s0 = defaultSwayParams(0);
  const s1 = defaultSwayParams(1);
  assert.ok(s0.amp >= 0.035 && s0.amp <= 0.055);
  assert.notEqual(s0.phase, s1.phase);

  const objs = [
    { id: "c1", label: "car", manifestSwayAmp: 0 },
    { id: "l1", label: "red paper lantern", manifestSwayAmp: 0.04 },
    { id: "t1", label: "tree", manifestSwayAmp: 0 },
    { id: "b1", label: "bench", manifestSwayAmp: 0 },
  ];

  // Auto mode (null/undefined)
  assert.equal(isObjectWindEnabled(objs[0], null), false);
  assert.equal(isObjectWindEnabled(objs[1], null), true);
  assert.equal(isObjectWindEnabled(objs[2], null), true);
  assert.equal(isObjectWindEnabled(objs[3], null), false);
  assert.deepEqual([...resolveActiveWindTypes(objs, null)].sort(), [
    "red paper lantern",
    "tree",
  ]);

  // Explicit list mode (only car)
  assert.equal(isObjectWindEnabled(objs[0], ["Car"]), true);
  assert.equal(isObjectWindEnabled(objs[1], ["Car"]), false);
  assert.deepEqual([...resolveActiveWindTypes(objs, ["Car"])], ["car"]);

  // None mode (empty array)
  assert.equal(isObjectWindEnabled(objs[1], []), false);
  assert.deepEqual([...resolveActiveWindTypes(objs, [])], []);
});

test("world-space mesh pivot wrapper sways in place and preserves front-anchored stretching", async () => {
  const THREE = await import("../frontend/node_modules/three/build/three.module.js");
  // Simulate a Unique 3D mesh whose vertices live in world space around (3, 2, -25)
  const geom = new THREE.BoxGeometry(1, 2, 2);
  geom.translate(3, 2, -25);
  const meshRoot = new THREE.Group();
  meshRoot.add(new THREE.Mesh(geom, new THREE.MeshBasicMaterial()));
  const box = new THREE.Box3().setFromObject(meshRoot);
  const frontMaxZ = box.max.z; // -24
  const pivotX = (box.min.x + box.max.x) * 0.5;
  const pivotY = box.max.y; // top-pivot hanging lantern
  const pivotZ = (box.min.z + box.max.z) * 0.5;

  const swayGroup = new THREE.Group();
  swayGroup.position.set(pivotX, pivotY, pivotZ);
  const pivotOffset = new THREE.Group();
  pivotOffset.position.set(-pivotX, -pivotY, -pivotZ);
  pivotOffset.add(meshRoot);
  swayGroup.add(pivotOffset);

  // Rotating swayGroup moves bottom tip slightly (<= height), NOT orbiting 25m around origin
  const bottomPt = new THREE.Vector3(3, 1, -25);
  swayGroup.rotation.z = 0.2;
  swayGroup.updateMatrixWorld(true);
  const bottomLocal = new THREE.Vector3(0, -2, 0).applyMatrix4(swayGroup.matrixWorld);
  assert.ok(bottomLocal.distanceTo(bottomPt) < 0.6, `expected local sway, got ${bottomLocal.distanceTo(bottomPt)}`);

  // Reset sway and test front-anchored length stretching on meshRoot
  swayGroup.rotation.z = 0;
  const factor = 1.5;
  meshRoot.scale.z = factor;
  meshRoot.position.z = computeFrontAnchoredZ(frontMaxZ, factor);
  swayGroup.updateMatrixWorld(true);
  const stretchedBox = new THREE.Box3().setFromObject(swayGroup);
  assert.ok(Math.abs(stretchedBox.max.z - frontMaxZ) < 1e-5);
  assert.ok(Math.abs((stretchedBox.max.z - stretchedBox.min.z) - 3.0) < 1e-5);
});
