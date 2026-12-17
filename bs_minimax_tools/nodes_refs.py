# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Reference nodes: declare each reference once, and let the pack keep wiring and prompt labels in step.

A BS_H3_REFS value is a plain list of entries: {"spec": RefSpec, "image" | "video" | "audio": media}.
BS H3 Reference Encode hands them to ComfyUI core's MiniMaxH3ReferenceToVideo in the order core numbers
them, so <Picture i> / <Video k> / <Audio j> in the prompt always match what is wired.
"""
from __future__ import annotations

from . import h3_grammar as G
from . import h3_grid as grid
from . import h3_light as L
from . import h3_windows as W

CATEGORY = "Bone-Studio/MiniMax H3/References"
REFS = "BS_H3_REFS"
SOUNDTRACK_USES = ("reuse 1:1 (fully_copy)", "reference only", "do not send")
RETENTIONS = ("auto",) + tuple(dict.fromkeys(G.VISUAL_RETENTION + G.AUDIO_RETENTION))


def make_entries(role, subject, subject_desc, retention, note, soundtrack_use, image=None, video=None, audio=None):
    """Entries for one BS H3 Reference node. A batch of pictures becomes one entry per picture."""
    if video is not None and image is not None:
        raise ValueError("BS H3 Reference: connect either an image or a video, not both. Chain a second node for the other.")
    if video is not None:
        kind = "video"
    elif image is not None:
        if audio is not None:
            raise ValueError("BS H3 Reference: a picture has no soundtrack. Chain a second BS H3 Reference for the audio.")
        kind = "image"
    elif audio is not None:
        kind = "audio"
    else:
        raise ValueError("BS H3 Reference: connect an image, a video or an audio.")
    if role == "auto":
        role = G.ROLES[kind][0]
    elif role not in G.ROLES[kind]:
        raise ValueError("BS H3 Reference: role '%s' does not fit %s. Use one of: %s."
                         % (role, {"image": "an image", "video": "a video", "audio": "an audio"}[kind], ", ".join(G.ROLES[kind])))
    allowed = G.AUDIO_RETENTION if kind == "audio" else G.VISUAL_RETENTION
    if retention != "auto" and retention not in allowed:
        raise ValueError("BS H3 Reference: retention '%s' does not fit this reference. Use auto or one of: %s." % (retention, ", ".join(allowed)))
    common = dict(role=role, subject=int(subject), subject_desc=subject_desc, retention=retention, note=note)
    if kind == "image":
        count = int(image.shape[0])
        return [{"spec": G.RefSpec("image", **common), "image": image[i:i + 1]} for i in range(count)]
    if kind == "video":
        send = audio is not None and soundtrack_use != "do not send"
        spec = G.RefSpec("video", has_audio=send, audio_role="soundtrack",
                         audio_retention="fully_copy" if soundtrack_use.startswith("reuse") else "reference", **common)
        return [{"spec": spec, "video": video, "audio": audio if send else None}]
    return [{"spec": G.RefSpec("audio", **common), "audio": audio}]


def specs_of(refs):
    return [e["spec"] for e in (refs or [])]


def wire_references(refs):
    """The four dicts core expects, keyed ref_image_N / ref_video_N / ref_video_audio_N / ref_audio_N."""
    images, videos, video_audios, audios = {}, {}, {}, {}
    for e in refs or []:
        kind = e["spec"].kind
        if kind == "image":
            images["ref_image_%d" % len(images)] = e["image"]
        elif kind == "video":
            idx = len(videos)
            videos["ref_video_%d" % idx] = e["video"]
            if e.get("audio") is not None:
                video_audios["ref_video_audio_%d" % idx] = e["audio"]
        else:
            audios["ref_audio_%d" % len(audios)] = e["audio"]
    return images, videos, video_audios, audios


def _core_reference_node():
    try:
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo
    except Exception as exc:  # pragma: no cover - depends on the host ComfyUI
        raise RuntimeError("BS H3 Reference Encode needs ComfyUI's MiniMax H3 nodes (ComfyUI 0.48 or newer): %s" % exc)
    return MiniMaxH3ReferenceToVideo


def _core_text_node():
    try:
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ImageToVideo
    except Exception as exc:  # pragma: no cover - depends on the host ComfyUI
        raise RuntimeError("BS H3 Long Take Encode needs ComfyUI's MiniMax H3 nodes (ComfyUI 0.48 or newer): %s" % exc)
    return MiniMaxH3ImageToVideo


def _unpack(output):
    """(conditioning, latent) from a V3 NodeOutput or a plain tuple."""
    if isinstance(output, (tuple, list)):
        return output[0], output[1]
    values = getattr(output, "result", None)
    if values is None:
        values = getattr(output, "args", None)
    if values is None or len(values) < 2:
        raise RuntimeError("unexpected result from MiniMaxH3ReferenceToVideo")
    return values[0], values[1]


class BSH3Reference:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "role": (["auto"] + list(G.ALL_ROLES), {"default": "auto",
                         "tooltip": "What this reference gives. Images: appearance, first/last frame, keyframe, environment, object, style, look. "
                                    "Videos: source video (to edit), motion, performance, camera, structure, continuation source, appearance. "
                                    "Audio: voice timbre, exact speech, soundtrack, music, sound effects. 'auto' = appearance / source video / voice timbre."}),
                "subject": ("INT", {"default": 0, "min": 0, "max": 9,
                                    "tooltip": "Bind this reference to <Subject N>. Several references with the same number describe one subject (for example a face picture, a motion video and a voice). 0 = not a subject."}),
                "subject_description": ("STRING", {"default": "", "multiline": False,
                                                   "tooltip": "Short description of the subject, e.g. 'the elderly sailor with a grey beard'. Needed once per subject."}),
                "retention": (list(RETENTIONS), {"default": "auto",
                                                 "tooltip": "How strictly it is kept. Pictures and videos: fully_preserved, partially_preserved, attribute_transfer, weak_reference. Audio: fully_copy, partially_copy, reference, weak_reference."}),
                "note": ("STRING", {"default": "", "multiline": False, "tooltip": "Optional: what exactly is kept, in your words. Replaces the default text of its retention line."}),
                "video_soundtrack": (list(SOUNDTRACK_USES), {"default": "reuse 1:1 (fully_copy)",
                                                             "tooltip": "Only for a video with an audio connected: reuse its sound as the final track, use it as a loose reference, or leave it out."}),
            },
            "optional": {
                "refs": (REFS, {"tooltip": "Previous references in the chain."}),
                "image": ("IMAGE", {"tooltip": "A reference picture. A batch adds one <Picture> per image, all with this role and subject."}),
                "video": ("IMAGE", {"tooltip": "A reference video as frames at 24 fps (use BS H3 Conform Video first)."}),
                "audio": ("AUDIO", {"tooltip": "Alone: a standalone reference audio. Together with a video: that video's soundtrack."}),
            },
        }

    RETURN_TYPES = (REFS, "STRING")
    RETURN_NAMES = ("refs", "label_map")
    FUNCTION = "add"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Declares one reference for MiniMax H3 Ref2VA and says what it is for. Chain as many as you need (9 "
                   "pictures, 3 videos, 3 standalone audios). The label map shows which <Picture>, <Video> and <Audio> "
                   "number each one gets; H3 Prompt and H3 Reference Encode use the same numbering.")

    def add(self, role, subject, subject_description, retention, note, video_soundtrack, refs=None, image=None, video=None, audio=None):
        out = list(refs or []) + make_entries(role, subject, subject_description, retention, note, video_soundtrack, image, video, audio)
        return (out, G.label_map_text(specs_of(out)))


class BSH3LabelMap:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"refs": (REFS,)}}

    RETURN_TYPES = ("STRING", "INT", "INT", "INT")
    RETURN_NAMES = ("label_map", "pictures", "videos", "audios")
    FUNCTION = "show"
    CATEGORY = CATEGORY
    DESCRIPTION = "Lists every declared reference with its slot and the label to use in the prompt, and counts the labels."

    def show(self, refs):
        specs = specs_of(refs)
        pictures, videos, audios = G.label_counts(specs)
        return (G.label_map_text(specs), pictures, videos, audios)


class BSH3ReferenceEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "width": ("INT", {"default": 1344, "min": 32, "max": 8192, "step": 32}),
                "height": ("INT", {"default": 768, "min": 32, "max": 8192, "step": 32}),
                "length": ("INT", {"default": 124, "min": 5, "max": 3600, "step": 17}),
                "ref_image_size": (["match", "max"], {"default": "match",
                                                      "tooltip": "'match' scales reference pictures to the generation's area; 'max' keeps up to 2048 px on the short edge for the best identity, and is slower."}),
                "strict": ("BOOLEAN", {"default": False, "tooltip": "Stop with an error when the prompt names a label that is not wired (instead of only reporting it)."}),
                # Last on purpose: a workflow saved when the prompt was a socket only keeps its other values in place.
                "prompt": ("STRING", {"default": "", "multiline": True,
                                      "placeholder": "The prompt. Type it here or connect a text.\n\nPlain words are enough: <Subject 1> walks along a wet street, stops "
                                                     "and turns her head.\nsound: rain, her footsteps on wet stone\n\nA finished six-section prompt is used as written.",
                                      "tooltip": "Type it here or connect a text (H3 Prompt, H3 Task Prompt). A finished prompt is used as written. Plain words are laid "
                                                 "out for you in the six sections, with the references of the refs input: name them in the text, <Subject 1> is the "
                                                 "person of picture_1. " + L.EXTRAS_HELP + " " + L.SHOTS_HELP + " " + L.DIALOGUE_HELP}),
            },
            "optional": {
                "refs": (REFS,),
                "vae": ("VAE", {"tooltip": "Video VAE. Without it the pictures and videos only reach the text encoder."}),
                "audio_vae": ("VAE", {"tooltip": "Audio VAE. Without it the audio only takes its label."}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "LATENT", "STRING", "STRING")
    RETURN_NAMES = ("positive", "latent", "label_map", "info")
    FUNCTION = "encode"
    CATEGORY = CATEGORY
    DESCRIPTION = ("The prompt and the references of a Ref2VA shot, encoded. Type the prompt on the node or connect it; plain words are laid "
                   "out in the six sections for you. Works through ComfyUI's own MiniMax H3 Reference To Video, wiring "
                   "every declared reference into the right slot. Checks the prompt against the wiring first: a label that "
                   "points at nothing is the most common silent failure. For masked edits, swap the latent output for the "
                   "one from NKD AV Latent.")

    def encode(self, clip, prompt, width, height, length, ref_image_size, strict, refs=None, vae=None, audio_vae=None):
        specs = specs_of(refs)
        label_map = G.label_map_text(specs)
        pictures, videos, audios = G.label_counts(specs)
        frames = grid.align_frame_count(length)
        typed = prompt
        # Plain words become the six sections, written from the references; a finished prompt goes through as it is.
        prompt, check, ok = L.light_prompt(typed, frames=frames, specs=L.auto_subjects(specs))
        if strict and not ok:
            raise ValueError("BS H3 Reference Encode: the prompt does not match the wiring.\n" + check)
        if prompt.strip() != str(typed).strip():
            check += "\n\nprompt sent to the model:\n" + prompt
        images, vids, vid_audios, auds = wire_references(refs)
        output = _core_reference_node().execute(clip, prompt, width, height, length, ref_image_size, vae, audio_vae,
                                                ref_images=images, ref_videos=vids, ref_video_audios=vid_audios, ref_audios=auds)
        positive, latent = _unpack(output)
        return (positive, latent, label_map, check)


class BSH3LongTakeEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "width": ("INT", {"default": 1344, "min": 32, "max": 8192, "step": 32}),
                "height": ("INT", {"default": 768, "min": 32, "max": 8192, "step": 32}),
                "length": ("INT", {"default": 719, "min": 22, "max": 3600, "step": 17,
                                   "tooltip": "Frames of the whole video at 24 fps, on the 17k+5 grid: 719 = 30 s, 362 = 15 s, 1450 = 60 s."}),
                "window": ("INT", {"default": 209, "min": 22, "max": 3600, "step": 17,
                                   "tooltip": "Frames the model samples at once (17k+5): as long as the machine allows at this size. "
                                              "A longer window means fewer joins. The info output lists the windows it makes."}),
                "overlap": ("INT", {"default": 39, "min": 5, "max": 3600, "step": 17,
                                    "tooltip": "Frames each window shares with the one before (17k+5). The end of one window is the start of the next."}),
                "ref_image_size": (["match", "max"], {"default": "match",
                                                      "tooltip": "'match' scales reference pictures to the generation's area; 'max' keeps up to 2048 px on the short edge for the best identity, and is slower."}),
                "strict": ("BOOLEAN", {"default": False, "tooltip": "Stop with an error when a window's prompt names a label that is not wired (instead of only reporting it)."}),
                "prompt": ("STRING", {"default": "", "multiline": True,
                                      "placeholder": "The whole take, by seconds.\n\nOne continuous shot, no cuts. <Subject 1> rows a small boat "
                                                     "across a lake at dawn.\n0: Close on her hands on the oars, the camera in the boat.\n"
                                                     "8: The camera rises above the boat and keeps rising.\n16: From high above, the boat is a dot "
                                                     "that draws a line on the water.\nsound: oars, water, birds far away",
                                      "tooltip": W.BEATS_HELP + " Each window is told the lines that happen while it runs. " + L.EXTRAS_HELP + " "
                                                 + L.DIALOGUE_HELP + " Keep spoken lines away from the joins the info output lists."}),
            },
            "optional": {
                "refs": (REFS, {"tooltip": "The references, from H3 MultiReference. Without them the take is made from the text alone."}),
                "vae": ("VAE", {"tooltip": "Video VAE. Without it the pictures and videos only reach the text encoder."}),
                "audio_vae": ("VAE", {"tooltip": "Audio VAE. Without it the audio only takes its label."}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "LATENT", "INT", "INT", "STRING")
    RETURN_NAMES = ("positive", "latent", "context_length", "context_overlap", "info")
    FUNCTION = "encode"
    CATEGORY = CATEGORY
    DESCRIPTION = ("The prompt of a video longer than the model samples at once, for ComfyUI's MiniMax H3 Context Windows. Write the "
                   "whole take once, by seconds; every window gets the part that happens while it runs, with the references of the "
                   "refs input. Wire context_length and context_overlap into MiniMax H3 Context Windows and turn its "
                   "split_conds_to_windows on (under its advanced inputs): then each window follows its own part.")

    def encode(self, clip, width, height, length, window, overlap, ref_image_size, strict, prompt, refs=None, vae=None, audio_vae=None):
        specs = specs_of(refs)
        plan = W.plan(length, window, overlap)
        prompts, check, ok = W.window_prompts(prompt, plan, specs=L.auto_subjects(specs))
        if strict and not ok:
            raise ValueError("BS H3 Long Take Encode: a window's prompt does not match the wiring.\n" + check)
        images, vids, vid_audios, auds = wire_references(refs)
        encoded, latent = {}, None
        for text in prompts:
            if text in encoded:
                continue
            if specs:
                output = _core_reference_node().execute(clip, text, width, height, plan.frames, ref_image_size, vae, audio_vae,
                                                        ref_images=images, ref_videos=vids, ref_video_audios=vid_audios, ref_audios=auds)
            else:
                output = _core_text_node().execute(clip, vae, text, width, height, plan.frames)
            encoded[text], latent = _unpack(output)
        # one conditioning per window, in the order core's split_conds_to_windows reads them
        positive = []
        for k in (W.cond_order(plan) if len(encoded) > 1 else [0]):
            positive = positive + list(encoded[prompts[k]])
        info = W.describe(plan) + ("\n\n" + G.label_map_text(specs) if specs else "") + "\n\n" + check
        return (positive, latent, plan.window_frames, plan.overlap_frames, info)


NODE_CLASS_MAPPINGS = {
    "BSH3Reference": BSH3Reference,
    "BSH3LabelMap": BSH3LabelMap,
    "BSH3ReferenceEncode": BSH3ReferenceEncode,
    "BSH3LongTakeEncode": BSH3LongTakeEncode,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "BSH3Reference": "BS H3 Reference",
    "BSH3LabelMap": "BS H3 Label Map",
    "BSH3ReferenceEncode": "BS H3 Reference Encode",
    "BSH3LongTakeEncode": "BS H3 Long Take Encode",
}
