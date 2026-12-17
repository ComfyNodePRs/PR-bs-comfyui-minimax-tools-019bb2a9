# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Planning nodes: human units in, legal MiniMax H3 numbers out."""
from __future__ import annotations

from . import h3_grid as grid

CATEGORY = "Bone-Studio/MiniMax H3/Plan"
GUIDE_OUTPUTS = 6


class BSH3Plan:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "seconds": ("FLOAT", {"default": 5.0, "min": 0.2, "max": 120.0, "step": 0.1,
                                      "tooltip": "Wanted duration. It is moved onto H3's 17k+5 frame grid at 24 fps (5 s -> 124 frames = 5.17 s)."}),
                "aspect": (list(grid.ASPECTS) + ["custom", "from image"], {"default": "16:9"}),
                "tier": (list(grid.TIERS), {"default": "final (768)",
                                            "tooltip": "Size of the canvas, by its short edge. 'draft' and 'preview' are for fast look-dev passes that you later regenerate or upscale; 'final' is the model's native size. HD, 2K, QHD and 4K are the high-resolution sizes on the grid of 32 (at 16:9: 1920x1088, 2048x1152, 2560x1440, 3840x2176), for the passes that run over an approved take. Changing the canvas changes picture, audio and dialogue."}),
                "rounding": (list(grid.ROUNDINGS), {"default": "nearest", "tooltip": "How the duration lands on the frame grid."}),
            },
            "optional": {
                "custom_aspect": ("STRING", {"default": "2.39:1", "tooltip": "Used when aspect is 'custom'. Written as W:H."}),
                "image": ("IMAGE", {"tooltip": "Used when aspect is 'from image': the canvas takes this image's proportions (first frame for i2va)."}),
            },
        }

    RETURN_TYPES = ("INT", "INT", "INT", "FLOAT", "STRING", "STRING")
    RETURN_NAMES = ("width", "height", "length", "seconds", "duration_text", "info")
    FUNCTION = "plan"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Seconds and aspect ratio in; a legal MiniMax H3 canvas (multiples of 32; 768 short edge and 768x1344 area cap at the native size, HD to 4K sizes above it) "
                   "and a legal length (17k+5 frames at 24 fps) out. duration_text is the S.SS value the FL2VA and L2VA "
                   "instruction lines need.")

    def plan(self, seconds, aspect, tier, rounding, custom_aspect="2.39:1", image=None):
        short_edge = grid.TIERS[tier]
        if aspect == "from image":
            if image is None:
                raise ValueError("aspect is 'from image' but no image is connected")
            aspect = "%d:%d" % (int(image.shape[2]), int(image.shape[1]))
        elif aspect == "custom":
            aspect = custom_aspect
        p = grid.plan(seconds, aspect, short_edge, rounding)
        return (p["width"], p["height"], p["frames"], p["seconds"], p["duration_text"], grid.describe_plan(p))


class BSH3GuidePositions:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "length": ("INT", {"default": 124, "min": 5, "max": 3600, "step": 17, "tooltip": "Clip length in frames (from BS H3 Plan)."}),
                "times": ("STRING", {"default": "0, 2.5, end", "multiline": False,
                                     "tooltip": "Where the guides go. Bare numbers are seconds, '36f' is a frame, 'end' is the last frame. Comma separated."}),
                "snap": ("BOOLEAN", {"default": True, "tooltip": "Move each anchor to the nearest multiple of 17, where H3 starts a video token. The last frame is never moved."}),
            },
        }

    RETURN_TYPES = ("STRING", "INT") + ("INT",) * GUIDE_OUTPUTS + ("STRING",)
    RETURN_NAMES = ("positions", "count") + tuple("pos_%d" % i for i in range(1, GUIDE_OUTPUTS + 1)) + ("info",)
    FUNCTION = "positions"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Turns times in seconds into guide frame positions that are legal for MiniMax H3: multiples of 17, at least "
                   "17 frames apart. Type the numbers into NKD MiniMax Guides (its position widgets take no wire) or connect "
                   "pos_N to the frame_idx of core Add Guide nodes. Unused pos_N outputs repeat the last position.")

    def positions(self, length, times, snap):
        pos, report = grid.guide_positions(times, length, snap)
        if not pos:
            raise ValueError("no guide times were given")
        padded = (pos + [pos[-1]] * GUIDE_OUTPUTS)[:GUIDE_OUTPUTS]
        if len(pos) > GUIDE_OUTPUTS:
            report.append("only the first %d positions have their own output; all %d are in 'positions'" % (GUIDE_OUTPUTS, len(pos)))
        return (", ".join(str(p) for p in pos), len(pos), *padded, "\n".join(report))


class BSH3UntilInfo:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "until": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.01,
                                    "tooltip": "The 'until' of a guide: the fraction of sampling during which it is obeyed."}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 200, "tooltip": "Sampler steps (used when no sigmas are connected; assumes the 'simple' scheduler)."}),
                "shift": ("FLOAT", {"default": grid.DEFAULT_SHIFT_VIDEO, "min": 0.1, "max": 100.0, "step": 0.1, "tooltip": "Video shift of MiniMax H3 Sigma Shift (12 by default)."}),
                "target_sigma": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01,
                                           "tooltip": "Optional: a sigma you want the guide to release at. The matching 'until' comes out in until_for_sigma. 0 = not used."}),
            },
            "optional": {"sigmas": ("SIGMAS", {"tooltip": "The real schedule, for an exact count of guided steps with any scheduler."})},
        }

    RETURN_TYPES = ("FLOAT", "INT", "FLOAT", "STRING")
    RETURN_NAMES = ("release_sigma", "guided_steps", "until_for_sigma", "info")
    FUNCTION = "info"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Shows what an 'until' value really means: the sigma at which the guide lets go and how many steps run "
                   "with it. sigma = shift*t / (1 + (shift-1)*t), t = 1 - until. With shift 12, until 0.5 still releases at "
                   "sigma 0.92: most of the picture is decided after that.")

    def info(self, until, steps, shift, target_sigma, sigmas=None):
        if sigmas is not None:
            schedule = [float(s) for s in sigmas]
        else:
            schedule = [grid.until_to_sigma(i / steps, shift) for i in range(steps)] + [0.0]
        guided, total, release = grid.steps_guided(until, schedule, shift)
        inverse = grid.sigma_to_until(target_sigma, shift) if target_sigma > 0 else until
        lines = ["until %.2f at shift %g -> the guide releases at sigma %.3f" % (until, shift, release),
                 "%d of %d steps run with the guide, %d run free" % (guided, total, total - guided)]
        if target_sigma > 0:
            lines.append("to release at sigma %.3f use until %.3f" % (target_sigma, inverse))
        lines.append("reference points at this shift: " + ", ".join("%.2f->%.2f" % (u, grid.until_to_sigma(u, shift)) for u in (0.25, 0.5, 0.75, 0.85, 0.9, 0.95)))
        return (release, guided, inverse, "\n".join(lines))


NODE_CLASS_MAPPINGS = {
    "BSH3Plan": BSH3Plan,
    "BSH3GuidePositions": BSH3GuidePositions,
    "BSH3UntilInfo": BSH3UntilInfo,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "BSH3Plan": "BS H3 Plan",
    "BSH3GuidePositions": "BS H3 Guide Positions",
    "BSH3UntilInfo": "BS H3 Until Info",
}
