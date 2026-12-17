// SPDX-License-Identifier: GPL-3.0-only
// Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
// Shows the text a BS H3 node reports (plan, label map, prompt check, wiring...) on the node itself.
import { app } from "../../scripts/app.js";
import { ComfyWidgets } from "../../scripts/widgets.js";

const WIDGET = "bs_h3_text";

function showText(node, parts) {
  const text = (parts || []).filter((t) => t !== undefined && t !== null && t !== "").join("\n\n");
  let widget = node.widgets?.find((w) => w.name === WIDGET);
  if (!widget) {
    widget = ComfyWidgets["STRING"](node, WIDGET, ["STRING", { multiline: true }], app).widget;
    widget.label = "result"; // the name the node interface prints above the text
    widget.options = widget.options || {};
    widget.options.serialize = false; // never sent with the prompt, so it cannot change what the node computes
    widget.options.read_only = true; // Nodes 2.0 reads this; the classic canvas reads the element's own flag, below
    widget.serialize = false; // not saved with the workflow
    if (widget.inputEl) {
      widget.inputEl.readOnly = true;
      widget.inputEl.style.opacity = "0.8";
      widget.inputEl.style.fontFamily = "monospace";
      widget.inputEl.style.fontSize = "11px";
    }
  }
  // Room for the whole text, up to about twenty lines: after that the text scrolls inside its box.
  const lines = text.split("\n").reduce((n, line) => n + 1 + Math.floor(line.length / 56), 0);
  const height = Math.max(58, 26 + Math.min(20, lines) * 15);
  widget.options.getMinHeight = () => height;
  widget.value = text;
  requestAnimationFrame(() => {
    const wanted = node.computeSize();
    node.setSize([Math.max(node.size[0], wanted[0], 360), Math.max(node.size[1], wanted[1])]);
    app.graph?.setDirtyCanvas(true, false);
  });
}

app.registerExtension({
  name: "BoneStudio.MinimaxTools.ShowText",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!/^BS(H3|Audio)/.test(nodeData?.name ?? "")) return;
    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      onExecuted?.apply(this, arguments);
      if (message?.text) showText(this, message.text);
    };
  },
});
