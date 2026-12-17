# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Every node of the pack, gathered for ComfyUI."""
from . import _meta, _ui, nodes_audio, nodes_image, nodes_media, nodes_multi, nodes_plan, nodes_prompt, nodes_refs, nodes_task, nodes_track

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
for _module in (nodes_plan, nodes_media, nodes_track, nodes_refs, nodes_prompt, nodes_image):
    NODE_CLASS_MAPPINGS.update(_module.NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_module.NODE_DISPLAY_NAME_MAPPINGS)

# Text each node shows on itself after it runs: (outputs to show, runs even with nothing connected after it).
_SHOWN = {
    "BSH3Plan": (("info",), True),
    "BSH3GuidePositions": (("info",), True),
    "BSH3UntilInfo": (("info",), True),
    "BSH3ConformVideo": (("info",), False),
    "BSH3ConformAudio": (("info",), False),
    "BSH3KeyframesFromVideo": (("info",), False),
    "BSH3MotionSpans": (("info",), True),
    "BSH3PassSpans": (("info",), False),
    "BSH3StableCrop": (("info",), False),
    "BSH3Reference": (("label_map",), False),
    "BSH3LabelMap": (("label_map",), True),
    "BSH3ReferenceEncode": (("info", "label_map"), False),
    "BSH3LongTakeEncode": (("info",), False),
    "BSH3Prompt": (("check", "prompt"), True),
    "BSH3Shot": (("preview",), False),
    "BSH3DialogueLine": (("dialogue",), False),
    "BSH3BasePrompt": (("check", "prompt"), True),
    "BSH3ReferencePrompt": (("check", "prompt"), True),
    "BSH3TaskPrompt": (("check", "wiring", "prompt"), True),
    "BSH3PromptLint": (("check",), True),
    "BSH3ImagePlan": (("info",), True),
    "BSH3ImagePrepare": (("info",), False),
    "BSH3ImageReference": (("label_map",), False),
    "BSH3ImageLabelMap": (("label_map",), True),
    "BSH3ImageEncode": (("info", "label_map"), False),
    "BSH3ImageCaption": (("check", "prompt"), True),
    "BSH3ImageEditBrief": (("check", "prompt"), True),
    "BSH3ImageTaskPrompt": (("check", "wiring", "prompt"), True),
    "BSH3ImagePromptLint": (("check",), True),
    "BSH3ImageParseEnhanced": (("info", "prompt"), True),
    "BSH3ImageCropRegion": (("info",), False),
    "BSH3ImageInpaintMask": (("info",), False),
}
for _name, (_outputs, _output_node) in _SHOWN.items():
    if not hasattr(NODE_CLASS_MAPPINGS[_name], "IMPL"):
        _ui.attach(NODE_CLASS_MAPPINGS[_name], _outputs, _output_node)

# The settings folded behind 'Show advanced' and the words the node search finds each node by.
_meta.apply(NODE_CLASS_MAPPINGS)

# The MultiReference nodes (growing inputs), the task prompts and the two audio prompts (a menu that changes the node's fields) are written with ComfyUI's own
# node API, which already carries their search words, their advanced settings and the text they show. They only exist inside ComfyUI.
MULTI_NODES = tuple(nodes_multi.NODE_CLASS_MAPPINGS) + tuple(nodes_task.NODE_CLASS_MAPPINGS)
AUDIO_NODES = tuple(nodes_audio.NODE_CLASS_MAPPINGS)
for _module in (nodes_multi, nodes_task, nodes_audio):
    NODE_CLASS_MAPPINGS.update(_module.NODE_CLASS_MAPPINGS)
    NODE_DISPLAY_NAME_MAPPINGS.update(_module.NODE_DISPLAY_NAME_MAPPINGS)

# Where the task prompts with their own fields exist, the earlier ones, with the same blanks for every task, leave the menus.
# They stay registered, so a workflow saved with them loads and runs as before.
OLDER_NODES = {"BSH3TaskPrompt": "BSH3Task", "BSH3ImageTaskPrompt": "BSH3ImageTask"}
for _old, _new in OLDER_NODES.items():
    if _new in NODE_CLASS_MAPPINGS:
        NODE_CLASS_MAPPINGS[_old].DEPRECATED = True
        NODE_DISPLAY_NAME_MAPPINGS[_old] = NODE_DISPLAY_NAME_MAPPINGS[_old] + " (older)"

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
