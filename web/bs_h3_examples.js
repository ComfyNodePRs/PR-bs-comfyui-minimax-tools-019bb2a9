// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
// Shows, in grey inside every empty text box of a node of this pack, the example its node definition carries: what to write there.
// The node interface draws the boxes without it. This only sets the boxes' placeholder text: it never touches a value, a
// widget or the workflow, and when the page is built another way it simply finds nothing to do.
import { app } from "../../scripts/app.js";

const EXAMPLES = new Map(); // node type -> { plain: {input: text}, menus: {menu: {choice: {input: text}}} }

function collect(inputs, plain, menus) {
  for (const group of [inputs?.required, inputs?.optional]) {
    for (const [name, spec] of Object.entries(group || {})) {
      const options = Array.isArray(spec) ? spec[1] : null;
      if (!options || typeof options !== "object") continue;
      if (typeof options.placeholder === "string" && options.placeholder) plain[name] = options.placeholder;
      // A menu that changes the node's fields lists them under each of its choices.
      if (Array.isArray(options.options) && options.options.some((choice) => choice && choice.inputs)) {
        menus[name] = {};
        for (const choice of options.options) {
          const own = {};
          collect(choice.inputs, own, {});
          menus[name][choice.key] = own;
        }
      }
    }
  }
}

function exampleFor(node, widgetName) {
  const known = EXAMPLES.get(node?.comfyClass ?? node?.type);
  if (!known || !widgetName) return "";
  if (known.plain[widgetName]) return known.plain[widgetName];
  const dot = widgetName.indexOf(".");
  if (dot < 1) return "";
  const menu = widgetName.slice(0, dot);
  const chosen = node.widgets?.find((w) => w.name === menu)?.value;
  return known.menus[menu]?.[chosen]?.[widgetName.slice(dot + 1)] ?? "";
}

function findNode(id) {
  const number = Number(id);
  return app.canvas?.graph?.getNodeById?.(number) ?? app.graph?.getNodeById?.(number) ?? null;
}

function paint() {
  const boxes = document.querySelectorAll(
    ["BSH3", "BSAudio"].map((p) => `[data-node-type^="${p}"] [data-widget-name] textarea, [data-node-type^="${p}"] [data-widget-type="text"] input`).join(", ")
  );
  for (const box of boxes) {
    const node = findNode(box.closest("[data-node-id]")?.dataset.nodeId);
    const text = exampleFor(node, box.closest("[data-widget-name]")?.dataset.widgetName);
    if (text && box.placeholder !== text) box.placeholder = text;
  }
}

let waiting = false;
function schedule() {
  if (waiting) return;
  waiting = true;
  setTimeout(() => {
    waiting = false;
    try {
      paint();
    } catch (error) {
      /* the examples are a comfort: a page built another way just goes without them */
    }
  }, 200);
}

app.registerExtension({
  name: "BoneStudio.MinimaxTools.Examples",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!/^BS(H3|Audio)/.test(nodeData?.name ?? "")) return;
    const plain = {};
    const menus = {};
    collect(nodeData.input, plain, menus);
    if (Object.keys(plain).length || Object.keys(menus).length) EXAMPLES.set(nodeData.name, { plain, menus });
  },
  async setup() {
    if (typeof MutationObserver === "undefined" || !document.body) return;
    new MutationObserver(schedule).observe(document.body, { childList: true, subtree: true, attributes: true, attributeFilter: ["data-widget-name"] });
    schedule();
  },
});
