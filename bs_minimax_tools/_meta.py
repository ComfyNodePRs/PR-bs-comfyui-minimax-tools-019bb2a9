# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""How the nodes present themselves in ComfyUI's node interface: which settings sit behind 'Show advanced' and the words the node
search finds each node by.

Both are read from the node definition by the frontend. An advanced setting keeps its place among the widgets, so a workflow saved before
it was marked loads with the same values; it is only folded away until the node's advanced settings are shown.
"""
from __future__ import annotations

# The settings that already have the right value for almost every shot. What a node is *for* stays in view.
ADVANCED = {
    "BSH3ConformAudio": ("fade_out_ms",),
    "BSH3ConformVideo": ("target_frames", "width", "height", "source_fps"),
    "BSH3Develop": ("shadows", "highlights", "temperature", "tint", "lut", "lut_strength", "lut_order", "custom_curve", "lut_path"),
    "BSH3ImageCaption": ("palette", "extra", "no_text", "style_notes"),
    "BSH3ImageEditBrief": ("extra_definitions", "extra_relations", "style_notes"),
    "BSH3ImageTaskPrompt": ("style_notes",),
    "BSH3ImageLLMBrief": ("style_notes",),
    "BSH3ImageEncode": ("strict", "weight_strength", "empty_image_until"),
    "BSH3ImageInpaintMask": ("snap",),
    "BSH3ImageParseEnhanced": ("fallback_aspect",),
    "BSH3ImagePlan": ("custom_width", "custom_height"),
    "BSH3ImagePrepare": ("allow_upscale",),
    "BSH3ImageReference": ("detail", "same_picture_as_previous"),
    "BSH3ImageSplitGrid": ("trim",),
    "BSH3KeyframesFromVideo": ("positions", "width", "height"),
    "BSH3LongTakeEncode": ("ref_image_size", "strict"),
    "BSH3MotionSpans": ("multiplier", "min_frames", "pad_frames", "merge_gap", "first_frame_number", "every", "context"),
    "BSH3PassSpans": ("first_frame_number", "every", "context"),
    "BSH3Plan": ("rounding",),
    "BSH3Prompt": ("language", "music", "summary", "extra_definitions", "extra_retention"),
    "BSH3PromptLint": ("pictures", "videos", "audios", "strict"),
    "BSH3ReferenceEncode": ("ref_image_size", "strict"),
    "BSH3ReferencePrompt": ("task_types", "extra_definitions", "extra_retention"),
    "BSH3Shot": ("cut_phrase",),
    "BSH3StableCrop": ("lock", "mask_expand", "mask_feather", "offset_x", "offset_y", "leave_frame", "max_enlarge"),
    "BSH3StableStitch": ("time_smooth", "border"),
    "BSH3TaskPrompt": ("voice", "music"),
    "BSH3UntilInfo": ("shift", "target_sigma"),
}

# What people type in the node search when they want the node and do not remember its name.
SEARCH = {
    "BSH3Plan": ("minimax", "video size", "resolution", "frame count", "duration", "aspect ratio"),
    "BSH3GuidePositions": ("minimax", "keyframe positions", "guide frames", "anchor times"),
    "BSH3UntilInfo": ("minimax", "guide strength", "until", "sigma"),
    "BSH3ConformVideo": ("minimax", "prepare video", "24 fps", "resize video", "trim video", "frame grid"),
    "BSH3ConformAudio": ("minimax", "prepare audio", "trim audio", "audio length", "silence"),
    "BSH3KeyframesFromVideo": ("minimax", "draft to final", "extract keyframes", "guide frames"),
    "BSH3MotionSpans": ("minimax", "derope", "fast motion", "roping", "motion detect"),
    "BSH3PassSpans": ("minimax", "derope", "passes", "slow clock", "face refiner"),
    "BSH3StableCrop": ("minimax", "face refiner", "zone refiner", "tracked crop", "stabilized crop", "crop and stitch", "detailer"),
    "BSH3StableStitch": ("minimax", "face refiner", "zone refiner", "paste back", "uncrop", "crop and stitch", "detailer"),
    "BSH3AnchorFrame": ("minimax", "zone refiner", "anchor still", "largest frame", "pick frame"),
    "BSH3AnchorInsert": ("minimax", "zone refiner", "anchor still", "keyframe", "first frame", "last frame"),
    "BSH3ReverseClip": ("minimax", "reverse video", "backwards", "play backwards", "reverse audio"),
    "BSH3Develop": ("minimax", "color grade", "tone curve", "lut", "exposure", "contrast", "saturation"),
    "BSH3Reference": ("minimax", "ref2va", "reference image", "reference video", "reference audio", "subject"),
    "BSH3LabelMap": ("minimax", "ref2va", "labels", "references list"),
    "BSH3ReferenceEncode": ("minimax", "ref2va", "reference to video", "conditioning", "encode references"),
    "BSH3LongTakeEncode": ("minimax", "long video", "long take", "context windows", "one minute", "sequence shot", "ref2va", "long generation"),
    "BSH3Prompt": ("minimax", "prompt", "simple prompt", "light prompt", "prompt builder", "t2va", "i2va", "fl2va", "ref2va", "text to video", "image to video"),
    "BSH3Shot": ("minimax", "multi shot", "cut", "camera move", "storyboard"),
    "BSH3DialogueLine": ("minimax", "speech", "dialogue", "lip sync", "voice line"),
    "BSH3BasePrompt": ("minimax", "prompt builder", "t2va", "i2va", "fl2va", "text to video", "image to video"),
    "BSH3ReferencePrompt": ("minimax", "prompt builder", "ref2va", "reference prompt"),
    "BSH3TaskPrompt": ("minimax", "prompt preset", "character swap", "head swap", "background swap", "face refine", "zone refine", "dubbing", "lip sync"),
    "BSH3PromptLint": ("minimax", "check prompt", "validate prompt", "prompt errors"),
    "BSH3LLMBrief": ("minimax", "prompt enhancer", "system prompt", "llm", "expand prompt"),
    "BSH3ImagePlan": ("minimax", "h3 image", "image size", "megapixels", "aspect ratio", "resolution"),
    "BSH3ImagePrepare": ("minimax", "h3 image", "resize image", "megapixels", "edit source"),
    "BSH3ImageReference": ("minimax", "h3 image", "reference image", "picture", "subject", "edit"),
    "BSH3ImageLabelMap": ("minimax", "h3 image", "labels", "references list"),
    "BSH3ImageEncode": ("minimax", "h3 image", "conditioning", "encode references", "prompt weight"),
    "BSH3ImageCaption": ("minimax", "h3 image", "prompt builder", "text to image", "caption"),
    "BSH3ImageEditBrief": ("minimax", "h3 image", "prompt builder", "edit prompt", "image edit"),
    "BSH3ImageTaskPrompt": ("minimax", "h3 image", "prompt preset", "replace", "relight", "restyle", "outfit", "character sheet", "storyboard"),
    "BSH3ImagePromptLint": ("minimax", "h3 image", "check prompt", "validate prompt"),
    "BSH3ImageLLMBrief": ("minimax", "h3 image", "prompt enhancer", "system prompt", "llm"),
    "BSH3ImageParseEnhanced": ("minimax", "h3 image", "prompt enhancer", "parse json", "clean prompt"),
    "BSH3ImageSplitGrid": ("minimax", "h3 image", "split sheet", "storyboard panels", "contact sheet", "grid to batch"),
    "BSH3ImageCropRegion": ("minimax", "h3 image", "inpaint crop", "crop and stitch", "detailer", "region"),
    "BSH3ImageRegisterCrop": ("minimax", "h3 image", "register", "align", "drift", "crop and stitch", "detailer"),
    "BSH3ImagePasteBack": ("minimax", "h3 image", "paste back", "uncrop", "crop and stitch", "detailer"),
    "BSH3ImageInpaintMask": ("minimax", "h3 image", "inpaint mask", "grow mask", "feather mask"),
}

_WIDGET_TYPES = ("INT", "FLOAT", "BOOLEAN", "STRING")


def is_widget(entry) -> bool:
    """True for an input that is drawn as a widget (a number, a switch, a text or a list of choices), not as a socket."""
    kind = entry[0]
    options = entry[1] if len(entry) > 1 else {}
    return (isinstance(kind, (list, tuple)) or kind in _WIDGET_TYPES or kind == "COMBO") and not options.get("forceInput")


def mark_advanced(cls, names):
    """Fold the named settings of a node behind 'Show advanced'. Their order, defaults and saved values do not change."""
    original = cls.INPUT_TYPES.__func__

    def input_types(klass):
        spec = original(klass)
        for group in ("required", "optional"):
            entries = spec.get(group) or {}
            for name in names:
                if name in entries:
                    entry = entries[name]
                    entries[name] = (entry[0], dict(entry[1] if len(entry) > 1 else {}, advanced=True))
        return spec

    cls.INPUT_TYPES = classmethod(input_types)
    cls.ADVANCED = tuple(names)
    return cls


def apply(mappings):
    """Give every node of the pack its advanced settings and its search words."""
    for name, names in ADVANCED.items():
        if not hasattr(mappings[name], "ADVANCED"):
            mark_advanced(mappings[name], names)
    for name, words in SEARCH.items():
        mappings[name].SEARCH_ALIASES = list(words)
