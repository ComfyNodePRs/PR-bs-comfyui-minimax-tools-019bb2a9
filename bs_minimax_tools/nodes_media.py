# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Media nodes: conform inputs for MiniMax H3, pick draft keyframes, find fast motion, develop the picture."""
from __future__ import annotations

from . import h3_grid as grid
from . import h3_media as media

CATEGORY_PLAN = "Bone-Studio/MiniMax H3/Plan"
CATEGORY_QUALITY = "Bone-Studio/MiniMax H3/Quality"
KEYFRAME_OUTPUTS = 6
CANVAS_MODES = ("from clip aspect", "custom width/height", "keep size")


class BSH3ConformVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "length_mode": (list(media.LENGTH_MODES), {"default": "nearest",
                                                           "tooltip": "How the frame count lands on H3's 17k+5 grid. To force an exact length, set target_frames in the advanced settings."}),
                "target_frames": ("INT", {"default": 0, "min": 0, "max": 3600,
                                          "tooltip": "Force this clip length (moved up to 17k+5). 0 = derive it from the clip. Shorter clips hold their last frame, longer ones are cut."}),
                "canvas": (list(CANVAS_MODES), {"default": "from clip aspect",
                                                "tooltip": "'from clip aspect' builds the legal H3 canvas for the clip's proportions; 'keep size' only fixes fps and length; 'custom width/height' uses the width and height of the advanced settings."}),
                "tier": (list(grid.TIERS), {"default": "final (768)", "tooltip": "Size used by 'from clip aspect', by its short edge. Above 768 these are the high-resolution sizes on the grid of 32 (at 16:9: 1920x1088, 2048x1152, 2560x1440, 3840x2176)."}),
                "width": ("INT", {"default": 1344, "min": 32, "max": 8192, "step": 32, "tooltip": "Used by 'custom width/height'."}),
                "height": ("INT", {"default": 768, "min": 32, "max": 8192, "step": 32, "tooltip": "Used by 'custom width/height'."}),
                "fit": (list(media.FIT_MODES), {"default": "crop (fill)"}),
                "source_fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 0.001,
                                         "tooltip": "Frame rate of the 'images' input. Ignored when a VIDEO is connected (its own rate is used)."}),
            },
            "optional": {
                "video": ("VIDEO", {"tooltip": "A loaded video: frames, audio and frame rate are read from it."}),
                "images": ("IMAGE", {"tooltip": "Frames, when you do not use the VIDEO input."}),
                "audio": ("AUDIO", {"tooltip": "Soundtrack to keep in step with the frames. Overrides the VIDEO's own audio."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "INT", "INT", "INT", "STRING", "STRING")
    RETURN_NAMES = ("images", "audio", "width", "height", "length", "duration_text", "info")
    FUNCTION = "conform"
    CATEGORY = CATEGORY_PLAN
    DESCRIPTION = ("Makes any clip legal for MiniMax H3 in one node: 24 fps (by frame selection, speed unchanged), a 17k+5 "
                   "frame count, a canvas in multiples of 32, and the soundtrack cut or padded to the same length. Use it "
                   "before reference videos, masked edits, structure videos and guides.")

    def conform(self, length_mode, target_frames, canvas, tier, width, height, fit, source_fps, video=None, images=None, audio=None):
        if video is not None:
            comps = video.get_components()
            images, source_fps = comps.images, float(comps.frame_rate)
            if audio is None:
                audio = comps.audio
        if images is None:
            raise ValueError("connect a VIDEO or an IMAGE batch")
        custom = canvas == "custom width/height"
        out, info = media.conform_video(images, source_fps, length_mode, target_frames,
                                        width if custom else 0, height if custom else 0, fit,
                                        grid.TIERS[tier], resize=canvas != "keep size")
        report = media.describe_conform(info)
        if audio is not None:
            audio, ainfo = media.conform_audio(audio, frames=info["frames"])
            if ainfo["trimmed_seconds"] > 0.02:
                report += "\naudio: %.2f s cut from the end" % ainfo["trimmed_seconds"]
            elif ainfo["padded_seconds"] > 0.02:
                report += "\naudio: %.2f s of silence added at the end" % ainfo["padded_seconds"]
        else:
            report += "\nno audio"
        return (out, audio, info["width"], info["height"], info["frames"], grid.duration_text(info["frames"]), report)


class BSH3ConformAudio:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "audio": ("AUDIO",),
                "length": ("INT", {"default": 0, "min": 0, "max": 3600,
                                   "tooltip": "Clip length in frames to fit the audio to. 0 = size the clip for the audio (rounded up to 17k+5)."}),
                "lead_silence": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 10.0, "step": 0.05,
                                           "tooltip": "Seconds of silence before the audio. About 0.5 s before the first syllable helps lip sync start cleanly."}),
                "tail_silence": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 10.0, "step": 0.05,
                                           "tooltip": "Seconds of silence after the audio when the clip is sized for it. Speech ending inside the last 17 frames degrades."}),
                "fade_out_ms": ("FLOAT", {"default": 30.0, "min": 0.0, "max": 2000.0, "step": 5.0, "tooltip": "Fade applied when the audio has to be cut."}),
            },
        }

    RETURN_TYPES = ("AUDIO", "INT", "FLOAT", "STRING", "STRING")
    RETURN_NAMES = ("audio", "length", "seconds", "duration_text", "info")
    FUNCTION = "conform"
    CATEGORY = CATEGORY_PLAN
    DESCRIPTION = ("Fits a recording to a MiniMax H3 clip. With length 0 it tells you the clip length the recording needs "
                   "(exact-voice shots are sized by the audio, not the other way round); with a length it pads or trims "
                   "the audio to that clip.")

    def conform(self, audio, length, lead_silence, tail_silence, fade_out_ms):
        out, info = media.conform_audio(audio, length, lead_silence, tail_silence, fade_out_ms)
        return (out, info["frames"], info["seconds"], grid.duration_text(info["frames"]), media.describe_audio(info))


class BSH3KeyframesFromVideo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The draft video (any resolution)."}),
                "length": ("INT", {"default": 0, "min": 0, "max": 3600, "tooltip": "Length in frames of the final clip. 0 = same as the draft."}),
                "every_blocks": ("INT", {"default": 2, "min": 1, "max": 12,
                                         "tooltip": "One keyframe every N blocks of 17 frames. 2 = every 34 frames (about 1.4 s)."}),
                "max_keyframes": ("INT", {"default": 6, "min": 1, "max": 12, "tooltip": "Spacing grows until no more than this many keyframes remain."}),
                "include_last": ("BOOLEAN", {"default": True, "tooltip": "Also take the last frame of the clip."}),
                "positions": ("STRING", {"default": "", "tooltip": "Optional explicit positions instead of the regular spacing: seconds, '34f', 'end'. They are snapped to multiples of 17."}),
                "width": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 32, "tooltip": "Resize the keyframes to the final canvas. 0 = keep the draft size."}),
                "height": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 32}),
            },
        }

    RETURN_TYPES = ("IMAGE",) + ("IMAGE",) * KEYFRAME_OUTPUTS + ("STRING", "INT", "STRING")
    RETURN_NAMES = ("keyframes",) + tuple("frame_%d" % i for i in range(1, KEYFRAME_OUTPUTS + 1)) + ("positions", "count", "info")
    FUNCTION = "pick"
    CATEGORY = CATEGORY_PLAN
    DESCRIPTION = ("Draft-to-final helper: takes frames of a low-resolution draft at positions that are legal guide anchors "
                   "(multiples of 17) and hands them out one per output, ready for the guide slots of NKD MiniMax Guides. "
                   "Type the listed positions into its position widgets and release the guides early (until about 0.85) "
                   "so the final pass redraws the detail. The final passes through those frames and is free between them; to keep "
                   "the draft's own take frame by frame, enlarge the draft with Lanczos and redraw the whole frame instead. Outputs beyond "
                   "'count' are empty.")

    def pick(self, images, length, every_blocks, max_keyframes, include_last, positions, width, height):
        n = int(images.shape[0])
        length = length or n
        if positions.strip():
            pos, _ = grid.guide_positions(positions, length, True)
            pos = pos[:max_keyframes]
        else:
            step = every_blocks
            pos = grid.keyframe_slots(length, step, include_last)
            while len(pos) > max_keyframes and step < 64:
                step += 1
                pos = grid.keyframe_slots(length, step, include_last)
        frames, src = media.pick_frames(images, pos, length)
        if width > 0 and height > 0:
            frames = media._resize_frames(frames, grid._round32(width), grid._round32(height), "crop (fill)")
        singles = [frames[i:i + 1] if i < len(pos) else None for i in range(KEYFRAME_OUTPUTS)]
        lines = ["%d keyframes for a %d-frame clip" % (len(pos), length)]
        lines += ["frame_%d -> position %d (%.2f s), draft frame %d" % (i + 1, p, p / grid.FPS, s) for i, (p, s) in enumerate(zip(pos, src))]
        if len(pos) > KEYFRAME_OUTPUTS:
            lines.append("only the first %d have their own output; all are in 'keyframes'" % KEYFRAME_OUTPUTS)
        return (frames, *singles, ", ".join(str(p) for p in pos), len(pos), "\n".join(lines))


MOTION_MODES = ("auto (peak of the clip)", "absolute", "relative to clip")


class BSH3MotionSpans:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "mode": (list(MOTION_MODES), {"default": MOTION_MODES[0],
                                              "tooltip": "'auto' marks what stands out in this clip: frames above 55% of its own peak motion, never below the threshold. "
                                                         "'absolute' compares against the threshold alone; 'relative to clip' flags frames that move 'multiplier' times more than the clip's median."}),
                "threshold": ("FLOAT", {"default": 0.08, "min": 0.001, "max": 1.0, "step": 0.005,
                                        "tooltip": "Motion energy (0..1). In 'auto' it is the floor under which nothing is marked (0.08 leaves a walking shot alone); "
                                                   "in 'absolute' it is the line itself: read the plot and place it just above the calm parts."}),
                "multiplier": ("FLOAT", {"default": 2.5, "min": 1.1, "max": 20.0, "step": 0.1}),
                "min_frames": ("INT", {"default": 4, "min": 1, "max": 200, "tooltip": "Ignore bursts shorter than this."}),
                "pad_frames": ("INT", {"default": 4, "min": 0, "max": 200, "tooltip": "Widen each span by this many frames on both sides (context for the repair)."}),
                "merge_gap": ("INT", {"default": 8, "min": 0, "max": 400, "tooltip": "Join spans closer than this."}),
                "first_frame_number": ("INT", {"default": 0, "min": 0, "max": 1, "tooltip": "0 if the node that reads the spans counts frames from 0, 1 if it counts from 1."}),
            },
            "optional": {
                "every": ("INT", {"default": 1, "min": 1, "max": 3, "tooltip": "The 'every' you will set on NKD Temporal Crop: only used to work out how long the slowed clip gets."}),
                "context": ("INT", {"default": 12, "min": 0, "max": 64, "tooltip": "The 'context' you will set on NKD Temporal Crop: only used to work out how long the slowed clip gets."}),
            },
        }

    RETURN_TYPES = ("STRING", "INT", "IMAGE", "STRING", "STRING", "INT")
    RETURN_NAMES = ("spans", "count", "plot", "info", "passes", "slowed_frames")
    OUTPUT_TOOLTIPS = ("All the spans, for the spans field of NKD Temporal Crop when they fit in one pass.", "How many spans.", "Motion of every frame with the threshold line.",
                       "What was found and what the slowed clip costs.",
                       "One line per pass, each a spans text whose slowed clip fits the model's trained length. One line means one pass is enough.",
                       "Frames the slowed clip would have with all the spans in a single pass (the model is trained up to 362).")
    FUNCTION = "detect"
    CATEGORY = CATEGORY_QUALITY
    DESCRIPTION = ("Finds where a clip moves fast, which is where MiniMax H3 smears ('roping'). The spans come out as text "
                   "such as '30-52, 90-110' for the spans field of NKD Temporal Crop, so only those moments are slowed "
                   "down, regenerated and stitched back. The plot shows the motion of every frame with the threshold line. "
                   "It also works out how long the slowed clip gets (each redrawn frame is held 4 frames) and, when that "
                   "leaves the model's trained length, splits the spans into passes that fit.")

    def detect(self, images, mode, threshold, multiplier, min_frames, pad_frames, merge_gap, first_frame_number, every=1, context=12):
        energy = media.motion_energy(images)
        floor = threshold
        if mode == MOTION_MODES[0]:
            threshold = media.peak_gate(energy, floor)
        elif mode != "absolute":
            threshold = media.relative_threshold(energy, multiplier)
        spans = media.spans_from_energy(energy, threshold, min_frames, pad_frames, merge_gap)
        text = media.format_spans(spans, first_frame_number)
        peak = max(energy) if energy else 0.0
        covered = sum(b - a + 1 for a, b in spans)
        lines = ["%d frames, peak motion %.3f, threshold %.3f" % (len(energy), peak, threshold)
                 + (" (55%% of the peak, floor %.3f)" % floor if mode == MOTION_MODES[0] else ""),
                 "%d span(s) covering %d frames (%.0f%% of the clip)" % (len(spans), covered, 100.0 * covered / max(1, len(energy)))]
        lines += ["span %d: %d-%d (%.2f s to %.2f s)" % (i + 1, a + first_frame_number, b + first_frame_number, a / grid.FPS, (b + 1) / grid.FPS)
                  for i, (a, b) in enumerate(spans)]
        slowed, passes = 0, []
        if not spans:
            lines.append("no fast motion above the threshold: nothing to repair")
        else:
            slowed = media.slowed_frames(spans, len(energy), every, context)
            passes = media.split_passes(spans, len(energy), every, context, grid.TRAINED_MAX_FRAMES)
            lines.append("slowed clip: about %d frames with every %d and context %d (trained range up to %d)" % (slowed, every, context, grid.TRAINED_MAX_FRAMES))
            if len(passes) > 1:
                lines.append("that is over the trained range: redraw it in %d passes, each one fed with the frames the previous pass returned" % len(passes))
                lines += ["pass %d: %s (about %d frames slowed)" % (i + 1, media.format_spans(p, first_frame_number), media.slowed_frames(p, len(energy), every, context))
                          for i, p in enumerate(passes)]
        passes_text = "\n".join(media.format_spans(p, first_frame_number) for p in passes)
        return (text, len(spans), media.energy_plot(energy, threshold, spans), "\n".join(lines), passes_text, slowed)


class BSH3PassSpans:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mask": ("MASK", {"tooltip": "The mask of what is redrawn, one per frame of the clip (the crop_mask of H3 Stable Crop, a roto)."}),
                "pass_index": ("INT", {"default": 1, "min": 1, "max": 32, "tooltip": "Which pass this is, counting from 1."}),
                "passes": ("INT", {"default": 0, "min": 0, "max": 32,
                                   "tooltip": "Into how many equal passes the whole clip is split. 0 = as few as fit the model's trained length. "
                                              "Not used when `spans` is filled in."}),
                "spans": ("STRING", {"default": "", "multiline": True,
                                     "tooltip": "Empty: the whole clip is redrawn. Or one line per pass, such as the `passes` output of H3 Motion Spans, "
                                                "to redraw only those stretches."}),
                "first_frame_number": ("INT", {"default": 0, "min": 0, "max": 1, "tooltip": "0 if the node that reads the spans counts frames from 0, 1 if it counts from 1."}),
            },
            "optional": {
                "every": ("INT", {"default": 1, "min": 1, "max": 3, "tooltip": "The 'every' of NKD Temporal Crop."}),
                "context": ("INT", {"default": 12, "min": 0, "max": 64, "tooltip": "The 'context' of NKD Temporal Crop."}),
            },
        }

    RETURN_TYPES = ("STRING", "MASK", "INT", "INT", "STRING")
    RETURN_NAMES = ("spans", "mask", "count", "slowed_frames", "info")
    OUTPUT_TOOLTIPS = ("The spans of this pass, for the spans field of NKD Temporal Crop.",
                       "The mask, emptied outside this pass: the context frames that ride along stay as they are and tie the pass to its neighbours.",
                       "How many passes there are.", "About how long this pass's slowed clip gets.", "Every pass with its length on the slowed clock.")
    FUNCTION = "plan"
    CATEGORY = CATEGORY_QUALITY
    DESCRIPTION = ("Plans the slowed-clock passes of a masked redraw (a face refiner with De-RoPE) and serves them one by one. "
                   "Slowed down, a clip is four times longer, so it rarely fits the model's trained length in one go: this node splits it into "
                   "passes, gives each pass its spans for NKD Temporal Crop and empties the mask outside them. Use one node per pass, "
                   "with pass_index 1, 2, ...; each pass starts from the frames the previous one returned.")

    def plan(self, mask, pass_index, passes, spans, first_frame_number, every=1, context=12):
        total = int(mask.shape[0])
        lines = [line.strip() for line in (spans or "").splitlines() if line.strip()]
        if lines:
            plan = [[(a - first_frame_number, b - first_frame_number) for a, b in media.parse_spans(line)] for line in lines]
        else:
            plan = media.clip_passes(total, passes, every, context, grid.TRAINED_MAX_FRAMES)
        if pass_index > len(plan):
            raise ValueError("pass_index %d, but there are %d pass(es): bypass this pass, or raise `passes`" % (pass_index, len(plan)))
        mine = plan[pass_index - 1]
        info = []
        for i, p in enumerate(plan):
            slowed = media.slowed_frames(p, total, every, context)
            info.append("pass %d: %s, about %d frames slowed%s%s" % (i + 1, media.format_spans(p, first_frame_number), slowed,
                                                                      " (over the trained %d: use more passes)" % grid.TRAINED_MAX_FRAMES
                                                                      if slowed > grid.TRAINED_MAX_FRAMES else "", "  <- this one" if i == pass_index - 1 else ""))
        import torch

        keep = torch.tensor(media.spans_cover(mine, total), dtype=mask.dtype, device=mask.device).reshape((-1,) + (1,) * (mask.dim() - 1))
        return (media.format_spans(mine, first_frame_number), mask * keep, len(plan), media.slowed_frames(mine, total, every, context),
                "%d frames in %d pass(es)\n" % (total, len(plan)) + "\n".join(info))


LUT_NONE = "none"
LUT_ORDERS = ("after the grade", "before the grade")


def lut_folders():
    """Where .cube files are looked for: ComfyUI's models/luts (and any 'luts' folder it knows), then this pack's own luts folder."""
    import os

    found = []
    try:
        import folder_paths
        try:
            found += list(folder_paths.get_folder_paths("luts"))
        except Exception:
            pass
        found.append(os.path.join(folder_paths.models_dir, "luts"))
    except Exception:
        pass
    found.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "luts"))
    out = []
    for folder in found:
        if folder not in out:
            out.append(folder)
    return out


def lut_files(folders=None):
    """{name shown in the node: full path} for every .cube file found, sub-folders included. The first folder wins on a name clash."""
    import os

    files = {}
    for folder in (folders if folders is not None else lut_folders()):
        if not os.path.isdir(folder):
            continue
        for root, _dirs, names in os.walk(folder):
            for name in sorted(names):
                if name.lower().endswith(".cube"):
                    shown = os.path.relpath(os.path.join(root, name), folder).replace(os.sep, "/")
                    files.setdefault(shown, os.path.join(root, name))
    return dict(sorted(files.items()))


def resolve_lut(lut, lut_path="", folders=None):
    """The file to load for the node's two LUT inputs, or None. A path typed by hand wins over the list."""
    import os

    path = str(lut_path or "").strip().strip('"')
    if path:
        if not os.path.isfile(path):
            raise ValueError("BS H3 Develop: the LUT file was not found: %s" % path)
        if not path.lower().endswith(".cube"):
            raise ValueError("BS H3 Develop: only .cube LUT files are supported (got %s)." % os.path.basename(path))
        return path
    if not lut or lut == LUT_NONE:
        return None
    files = lut_files(folders)
    if lut not in files:
        raise ValueError("BS H3 Develop: the LUT '%s' is no longer in the luts folders (%s). Pick another one or set it to none."
                         % (lut, "; ".join(folders if folders is not None else lut_folders())))
    return files[lut]


class BSH3Develop:
    @classmethod
    def INPUT_TYPES(cls):
        f = lambda default, low, high, tip, step=0.05: ("FLOAT", {"default": default, "min": low, "max": high, "step": step, "tooltip": tip})  # noqa: E731
        return {
            "required": {
                "images": ("IMAGE",),
                "curve": (["none"] + list(media.DEVELOP_CURVES) + ["custom"], {"default": "v3 (default)",
                          "tooltip": "The tone curve on L*. v3 lifts the crushed shadows of MiniMax H3 decodes and opens the midtones; v2 is brighter in the mids. 'none' skips it. 'custom' reads custom_curve in the advanced settings, where the fine grade and the LUT also are."}),
                "strength": f(1.0, 0.0, 1.0, "How much of the tone curve is applied."),
                "exposure": f(0.0, -3.0, 3.0, "In stops, applied in linear light before the curve."),
                "contrast": f(0.0, -1.0, 1.0, "An S-curve around mid grey that never clips black or white."),
                "shadows": f(0.0, -1.0, 1.0, "Lifts or lowers the dark tones; pure black stays black."),
                "highlights": f(0.0, -1.0, 1.0, "Lifts or lowers the bright tones; pure white stays white."),
                "saturation": f(1.0, 0.0, 2.0, "0 is black and white, 1 leaves colour as it is."),
                "temperature": f(0.0, -1.0, 1.0, "Positive warms the picture, negative cools it. A neutral grey keeps its brightness."),
                "tint": f(0.0, -1.0, 1.0, "Positive goes to magenta, negative to green."),
                "lut": ([LUT_NONE] + list(lut_files()), {"default": LUT_NONE,
                        "tooltip": "A .cube LUT from ComfyUI's models/luts folder or this pack's luts folder. Use LUTs made for Rec.709 / sRGB pictures."}),
                "lut_strength": f(1.0, 0.0, 1.0, "How much of the LUT is mixed in."),
                "lut_order": (list(LUT_ORDERS), {"default": "after the grade",
                              "tooltip": "A look LUT goes after the grade. Put it before when the LUT is a technical conversion and you grade on top."}),
            },
            "optional": {
                "custom_curve": ("STRING", {"default": "0:7, 3:13, 13:28, 25:37, 50:57, 75:80, 87:90.5, 89:93, 100:100", "multiline": False,
                                            "tooltip": "Used when curve is 'custom'. Points as in:out on the L* scale (0-100)."}),
                "lut_path": ("STRING", {"default": "", "multiline": False,
                                        "tooltip": "Optional: the full path of a .cube file anywhere on disk. When set, it is used instead of the list."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "info")
    FUNCTION = "develop"
    CATEGORY = CATEGORY_QUALITY
    DESCRIPTION = ("Develops the decoded picture: the studio's L* tone curve (lifts the crushed shadows and opens the midtones of "
                   "MiniMax H3 decodes without touching colour), then your own grade (exposure, contrast, shadows, highlights, "
                   "saturation, temperature, tint) and a .cube LUT. Apply it once, after the last decode and before delivery, "
                   "never between two generation passes.")

    def develop(self, images, curve, strength, exposure=0.0, contrast=0.0, shadows=0.0, highlights=0.0, saturation=1.0, temperature=0.0,
                tint=0.0, lut=LUT_NONE, lut_strength=1.0, lut_order="after the grade", custom_curve="", lut_path=""):
        import os

        points = None if curve == "none" else media.parse_curve(custom_curve) if curve == "custom" else media.DEVELOP_CURVES[curve]
        path = resolve_lut(lut, lut_path)
        table = media.load_cube(path) if path and lut_strength > 0 else None
        out = images
        if table is not None and lut_order == "before the grade":
            out = media.apply_lut(out, table, lut_strength)
        out = media.develop(out, points, strength, exposure, contrast, shadows, highlights, saturation, temperature, tint)
        if table is not None and lut_order != "before the grade":
            out = media.apply_lut(out, table, lut_strength)
        grade = [("exposure %+.2f stops" % exposure) if exposure else "", ("contrast %+.2f" % contrast) if contrast else "",
                 ("shadows %+.2f" % shadows) if shadows else "", ("highlights %+.2f" % highlights) if highlights else "",
                 ("saturation %.2f" % saturation) if saturation != 1.0 else "", ("temperature %+.2f" % temperature) if temperature else "",
                 ("tint %+.2f" % tint) if tint else ""]
        steps = ["tone curve %s at %d%%" % (curve, round(100 * strength)) if points is not None and strength > 0 else "no tone curve",
                 "grade: " + (", ".join(g for g in grade if g) or "neutral")]
        if table is not None:
            line = "%s (%s) at %d%%" % (table.text(), os.path.basename(path), round(100 * lut_strength))
            steps = [line] + steps if lut_order == "before the grade" else steps + [line]
        else:
            steps.append("no LUT")
        return (out, "\n".join(steps))


NODE_CLASS_MAPPINGS = {
    "BSH3ConformVideo": BSH3ConformVideo,
    "BSH3ConformAudio": BSH3ConformAudio,
    "BSH3KeyframesFromVideo": BSH3KeyframesFromVideo,
    "BSH3MotionSpans": BSH3MotionSpans,
    "BSH3PassSpans": BSH3PassSpans,
    "BSH3Develop": BSH3Develop,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "BSH3ConformVideo": "BS H3 Conform Video",
    "BSH3ConformAudio": "BS H3 Conform Audio",
    "BSH3KeyframesFromVideo": "BS H3 Keyframes From Video",
    "BSH3MotionSpans": "BS H3 Motion Spans",
    "BSH3PassSpans": "BS H3 Pass Spans",
    "BSH3Develop": "BS H3 Develop",
}
