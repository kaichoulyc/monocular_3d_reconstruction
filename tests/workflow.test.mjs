import assert from "node:assert/strict";
import test from "node:test";

import { Workflow, stageNamesForMode } from "../web/workflow.js";

function createMockElement(tag) {
  const attrs = new Map();
  const styles = new Map();
  return {
    tagName: tag.toUpperCase(),
    className: "",
    textContent: "",
    children: [],
    dateTime: "",
    style: {
      setProperty(name, value) {
        styles.set(name, value);
      },
      getPropertyValue(name) {
        return styles.get(name) ?? "";
      },
    },
    setAttribute(name, value) {
      attrs.set(name, String(value));
    },
    getAttribute(name) {
      return attrs.get(name) ?? null;
    },
    removeAttribute(name) {
      attrs.delete(name);
    },
    toggleAttribute(name, force) {
      if (force === undefined) {
        if (attrs.has(name)) attrs.delete(name);
        else attrs.set(name, "");
      } else if (force) {
        attrs.set(name, "");
      } else {
        attrs.delete(name);
      }
    },
    hasAttribute(name) {
      return attrs.has(name);
    },
    append(...nodes) {
      this.children.push(...nodes);
    },
    replaceChildren(...nodes) {
      this.children = [...nodes];
    },
  };
}

test("stageNamesForMode returns exact stage keys for layered, subject360, and full", () => {
  assert.deepEqual(stageNamesForMode("subject360"), [
    "upload",
    "queue",
    "segment",
    "inpaint",
    "predict_bg",
    "predict_fg",
    "complete_360",
    "fuse",
    "pack",
    "preview",
  ]);
  assert.deepEqual(stageNamesForMode("layered"), [
    "upload",
    "queue",
    "segment",
    "inpaint",
    "predict_bg",
    "predict_fg",
    "merge",
    "pack",
    "preview",
  ]);
  assert.deepEqual(stageNamesForMode("full"), [
    "upload",
    "queue",
    "objects",
    "geometry",
    "warm_fit",
    "refine",
    "pack",
    "preview",
  ]);
});

test("Workflow.configure('subject360') renders all 10 stages and tracks timings", () => {
  const prevDocument = globalThis.document;
  globalThis.document = { createElement: createMockElement };

  try {
    const list = createMockElement("ol");
    const total = createMockElement("strong");
    const summary = createMockElement("p");
    const workflow = new Workflow(list, total, summary);

    workflow.configure("subject360");
    assert.equal(list.children.length, 10);
    assert.deepEqual([...workflow.rows.keys()], [
      "upload",
      "queue",
      "segment",
      "inpaint",
      "predict_bg",
      "predict_fg",
      "complete_360",
      "fuse",
      "pack",
      "preview",
    ]);

    workflow.update({
      current: null,
      seconds: {
        upload: 0.2,
        queue: 0.1,
        segment: 1.4,
        inpaint: 2.0,
        predict_bg: 3.1,
        predict_fg: 2.9,
        complete_360: 18.5,
        fuse: 1.2,
        pack: 0.5,
        preview: 0.3,
      },
    });
    assert.equal(total.textContent, "30.2 s");
    assert.match(summary.textContent, /18\.5 s/);
    assert.equal(workflow.rows.get("complete_360").row.hasAttribute("data-slowest"), true);
  } finally {
    globalThis.document = prevDocument;
  }
});
