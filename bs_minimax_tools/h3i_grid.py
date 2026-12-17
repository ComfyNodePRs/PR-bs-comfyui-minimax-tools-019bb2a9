# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Canvas and reference arithmetic for the still-image models of the MiniMax H3 family.

Three ways to get a still out of H3 in ComfyUI, each with its own numbers (checked against ComfyUI
0.48.1 core `comfy_extras/nodes_minimax_h3.py` and the official workflow templates):

  h3-image       MiniMax H3-Image, the dedicated image model. Native around 16 MP; the official notes
                 give about 4 to 20 MP, and in Bone-Studio's production it holds very well up to 32 MP.
                 6 steps, CFG 1, euler + simple.
  p-h3-image     Pruna's p-image on the H3 FL2VA transformer with its LoRA, text encoder and VAE.
                 Around 8 MP (2912x2912). 8 fixed sigmas, er_sde, ModelSamplingMiniMaxH3 at 1.0 / 1.0.
  h3-video still The FL2VA video model asked for a single frame. Around 1 MP. 30 steps
                 res_multistep + simple, or 8 with the turbo LoRA.

A megapixel here is 1024 x 1024 pixels, the unit ComfyUI's "scale total pixels" uses and the one the
official size tables are built on. Every side is a multiple of 32.

Pure Python: no torch, no ComfyUI imports.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction

MULTIPLE = 32
MEGAPIXEL = 1024 * 1024
LATENT_DOWNSCALE = 16           # the VAE: one latent cell per 16 x 16 pixels (masks work on this grid)
TOKEN_PIXELS = 32               # the transformer patches latents 2 x 2: one token per 32 x 32 pixels
PROMPT_TOKEN_LIMIT = 4096       # text beyond it is cut off

# MiniMaxH3ImageConditioning
REF_VISION_SHORT_EDGE = 1024    # every picture reaches the text encoder at exactly this short edge
REF_VAE_MIN_SHORT_EDGE = 1024   # ... and the VAE with its short edge inside [1024, 2048]
REF_VAE_MAX_SHORT_EDGE = 2048
NODE_DEFAULT_SIDE = 2048        # width/height 0 without pictures
MAX_REFERENCES = 100
API_MAX_REFERENCES = 16         # the partner node (MiniMax H3 Image)
API_MAX_PROMPT_CHARS = 8000
API_MIN_PIXELS = 655_360        # hosted API custom sizes
API_MAX_PIXELS = 20_000_000
API_MAX_ASPECT = 3.0            # 1:3 to 3:1

# PH3ImageConditioning
PH3_DEFAULT_SIDE = 2912
PH3_VISION_PIXELS = 1024 * 1024
PH3_MAX_REFERENCES = 9
PH3_SIGMAS = "1.0, 0.984753, 0.967905, 0.951688, 0.925372, 0.881923, 0.810083, 0.528718, 0.0"

# The ratios the official prompt enhancer may choose, widest to tallest.
ASPECTS = {
    "21:9": (21, 9),
    "16:9": (16, 9),
    "3:2": (3, 2),
    "4:3": (4, 3),
    "5:4": (5, 4),
    "1:1": (1, 1),
    "4:5": (4, 5),
    "3:4": (3, 4),
    "2:3": (2, 3),
    "9:16": (9, 16),
}


# How Bone-Studio samples H3-Image (RES4LYF's ClownsharK samplers, NKD's sigma curve). The first two steps run under CFG 1.
STUDIO_SIGMAS = "1.0, 0.977, 0.897, 0.746, 0.520, 0.240, 0.0"
STUDIO_SAMPLING = ("ClownsharKSampler, linear/euler, eta 0.85, 2 of the 6 steps at CFG 0.7 (up to 0.85 for more stability), then "
                   "ClownsharkChainsampler, linear/euler, eta 1, CFG 1, with ClownOptions Sigma Scaling s_noise 0.95 (the re-noise strength). "
                   "Sigmas " + STUDIO_SIGMAS + " (NKD Sigmas Curve, 6 steps).")
SEED_RULE = ("Editing a generated picture: never reuse the seed that made it. The same noise on the same canvas comes back as "
             "coloured speckle and the edit sticks to the source.")


@dataclass(frozen=True)
class Family:
    key: str
    title: str
    native_mp: float
    min_mp: float
    max_mp: float
    steps: int
    cfg: float
    sampler: str
    scheduler: str
    shift: str
    conditioning: str
    notes: tuple = field(default_factory=tuple)

    def settings_text(self) -> str:
        if self.key == "h3-image":
            return ("studio recipe (ClownsharKSampler: 2 steps at CFG 0.7, then CFG 1 with re-noise 0.95) "
                    "or the official template (KSampler, %d steps, CFG %g, %s + %s)" % (self.steps, self.cfg, self.sampler, self.scheduler))
        return "%d steps, CFG %g, %s + %s, shift %s" % (self.steps, self.cfg, self.sampler, self.scheduler, self.shift)


FAMILIES = {
    "h3-image": Family(
        "h3-image", "MiniMax H3-Image", 16.0, 8.0, 32.0, 6, 1.0, "euler", "simple", "none (leave the model as loaded)",
        "MiniMax H3 Image Conditioning",
        ("Size: native around 16 MP. Work from 8 MP up, 4 MP is too small for this model. The official notes give about 4 to 20 MP; "
         "Bone-Studio runs it up to 32 MP with very good results.",
         "Studio sampling: " + STUDIO_SAMPLING,
         "Official template sampling: plain KSampler, 6 steps, CFG 1, euler + simple.",
         "Either way the negative is a Conditioning Zero Out, and the six distilled steps are fixed by the checkpoint.",
         SEED_RULE,
         "Reference pictures: 1024 px on the short edge is the floor, 2048 px when identity matters.")),
    "p-h3-image": Family(
        "p-h3-image", "p-h3-image (Pruna)", 8.0, 2.0, 9.0, 8, 1.0, "er_sde", "ManualSigmas", "ModelSamplingMiniMaxH3 1.0 / 1.0",
        "p-h3-image Conditioning",
        ("Manual sigmas: " + PH3_SIGMAS,
         "ComfyUI's template samples with er_sde; Pruna's own workflow uses euler with the same sigmas.",
         "8 MP for text to image, 4 or 8 MP for edits.",
         "Prompt format: 'Aspect ratio: W:H' on one line, then 'Request: ...'. Keep that ratio equal to the canvas.")),
    "h3-video still": Family(
        "h3-video still", "MiniMax H3 FL2VA as a still", 1.0, 0.5, 1.2, 30, 1.0, "res_multistep", "simple", "the video default (12 / 3)",
        "CLIP Text Encode + Empty Latent Image",
        ("8 steps with the FL2V turbo LoRA.",
         "Split the AV latent (LTXV Separate AV Latent) before the VAE decode.")),
}
FAMILY_NAMES = tuple(FAMILIES)


def round_to(value: float, multiple: int = MULTIPLE) -> int:
    return max(multiple, int(round(value / multiple)) * multiple)


def megapixels(width: int, height: int) -> float:
    return width * height / MEGAPIXEL


def parse_aspect(text) -> tuple:
    """'16:9', '16/9', '16x9', '1.778' or a (w, h) pair -> (w, h) as positive numbers."""
    if isinstance(text, (tuple, list)) and len(text) == 2:
        w, h = float(text[0]), float(text[1])
    else:
        raw = str(text).strip().lower().replace(" ", "")
        for sep in (":", "/", "x"):
            if sep in raw:
                a, b = raw.split(sep, 1)
                w, h = float(a), float(b)
                break
        else:
            w, h = float(raw), 1.0
    if not (w > 0 and h > 0):
        raise ValueError("an aspect ratio needs two positive numbers, got %r" % (text,))
    return w, h


def size_for(aspect, megapixel_target: float = 16.0, multiple: int = MULTIPLE) -> tuple:
    """Width and height for an aspect ratio at a megapixel target, each side rounded to `multiple`.

    Reproduces the official tables: 16 MP gives 4096x4096, 4736x3552, 5024x3360, 5472x3072 and
    6272x2688; 8 MP gives 2912x2912, 3360x2496, 3552x2368 and 3872x2176.
    """
    w, h = parse_aspect(ASPECTS.get(aspect, aspect) if isinstance(aspect, str) else aspect)
    if megapixel_target <= 0:
        raise ValueError("megapixels must be positive")
    area = megapixel_target * MEGAPIXEL
    width = math.sqrt(area * w / h)
    return round_to(width, multiple), round_to(width * h / w, multiple)


def reduced_ratio(width: int, height: int) -> str:
    """The exact lowest-terms ratio of a picture, e.g. 5472x3072 -> '57:32'."""
    f = Fraction(int(width), int(height))
    return "%d:%d" % (f.numerator, f.denominator)


def closest_aspect(width: float, height: float, names=None) -> str:
    """The allowed ratio closest to width / height (compared on a log scale, so 2:1 and 1:2 are symmetric)."""
    names = list(names or ASPECTS)
    target = math.log(width / height)
    return min(names, key=lambda n: abs(math.log(ASPECTS[n][0] / ASPECTS[n][1]) - target))


def fit_to_megapixels(width: int, height: int, megapixel_target: float, multiple: int = MULTIPLE,
                      allow_upscale: bool = True) -> tuple:
    """A picture's own shape scaled to a megapixel target, sides rounded to `multiple`.

    This is what the official edit template does to the picture to edit ("scale total pixels", then
    "scale to multiple"). With megapixel_target 0 only the rounding is applied.
    """
    if megapixel_target and megapixel_target > 0:
        scale = math.sqrt(megapixel_target * MEGAPIXEL / (width * height))
        if not allow_upscale:
            scale = min(1.0, scale)
    else:
        scale = 1.0
    return round_to(width * scale, multiple), round_to(height * scale, multiple)


def _short_edge_size(width: int, height: int, low: int, high: int) -> tuple:
    scale = min(max(min(width, height), low), high) / min(width, height)
    return round_to(width * scale), round_to(height * scale)


def _within_area(width: int, height: int, pixels: float) -> tuple:
    scale = min(1.0, math.sqrt(pixels / (width * height)))
    return round_to(width * scale), round_to(height * scale)


def ref_vision_size(width: int, height: int, family: str = "h3-image", canvas=None) -> tuple:
    """The size a reference picture has when the text encoder looks at it."""
    if family == "p-h3-image":
        return _within_area(width, height, PH3_VISION_PIXELS)
    return _short_edge_size(width, height, REF_VISION_SHORT_EDGE, REF_VISION_SHORT_EDGE)


def ref_vae_size(width: int, height: int, family: str = "h3-image", canvas=None) -> tuple:
    """The size a reference picture is VAE-encoded at (what the transformer is anchored to).

    h3-image: short edge clamped into [1024, 2048]. p-h3-image: shrunk (never enlarged) to the canvas area.
    """
    if family == "p-h3-image":
        area = (canvas[0] * canvas[1]) if canvas else PH3_DEFAULT_SIDE ** 2
        return _within_area(width, height, area)
    return _short_edge_size(width, height, REF_VAE_MIN_SHORT_EDGE, REF_VAE_MAX_SHORT_EDGE)


def default_canvas(first_image=None, family: str = "h3-image") -> tuple:
    """The canvas the core node picks when width and height are left at 0."""
    if first_image:
        return ref_vae_size(first_image[0], first_image[1], family)
    side = PH3_DEFAULT_SIDE if family == "p-h3-image" else NODE_DEFAULT_SIDE
    return side, side


def tokens(width: int, height: int) -> int:
    return (width // TOKEN_PIXELS) * (height // TOKEN_PIXELS)


def light_reference_size(width: int, height: int) -> tuple:
    """A size that makes h3-image encode the picture at its minimum (1024 short edge): a quarter of the
    tokens of a full 2048 reference. Only shrinks."""
    if min(width, height) <= REF_VAE_MIN_SHORT_EDGE:
        return width, height
    return _short_edge_size(width, height, REF_VAE_MIN_SHORT_EDGE, REF_VAE_MIN_SHORT_EDGE)


@dataclass
class Budget:
    canvas: tuple
    canvas_tokens: int
    refs: list                      # (index, source size, vae size, tokens)
    total_tokens: int

    @property
    def ref_tokens(self) -> int:
        return sum(r[3] for r in self.refs)

    @property
    def overhead(self) -> float:
        """Reference tokens as a fraction of the canvas tokens."""
        return self.ref_tokens / self.canvas_tokens if self.canvas_tokens else 0.0

    def text(self) -> str:
        lines = ["canvas %dx%d = %.1f MP, %d tokens" % (self.canvas[0], self.canvas[1], megapixels(*self.canvas), self.canvas_tokens)]
        for index, src, vae, tok in self.refs:
            lines.append("<Picture %d> %dx%d -> encoded at %dx%d, %d tokens (%.0f%% of the canvas)"
                         % (index, src[0], src[1], vae[0], vae[1], tok, 100.0 * tok / self.canvas_tokens))
        if self.refs:
            lines.append("total %d tokens: the references add %.0f%% on top of the canvas" % (self.total_tokens, 100.0 * self.overhead))
        return "\n".join(lines)


def budget(canvas, ref_sizes=(), family: str = "h3-image") -> Budget:
    """How much each reference picture weighs next to the canvas, in transformer tokens.

    Attention cost grows faster than linearly with the total, so this is a floor for the extra time and
    memory, useful to decide which references deserve full detail.
    """
    canvas = (int(canvas[0]), int(canvas[1]))
    refs = []
    for i, (w, h) in enumerate(ref_sizes, start=1):
        vae = ref_vae_size(int(w), int(h), family, canvas)
        refs.append((i, (int(w), int(h)), vae, tokens(*vae)))
    canvas_tokens = tokens(*canvas)
    return Budget(canvas, canvas_tokens, refs, canvas_tokens + sum(r[3] for r in refs))


@dataclass
class ImagePlan:
    family: str
    width: int
    height: int
    aspect: str
    megapixels: float
    warnings: list

    def text(self) -> str:
        fam = FAMILIES[self.family]
        lines = ["%s: %dx%d (%s, %.1f MP, exact ratio %s)" % (fam.title, self.width, self.height, self.aspect, self.megapixels,
                                                             reduced_ratio(self.width, self.height)),
                 "sampling: " + fam.settings_text(),
                 "conditioning: " + fam.conditioning]
        lines += list(fam.notes)
        lines += ["warn   " + w for w in self.warnings]
        return "\n".join(lines)


def plan(family: str = "h3-image", aspect="1:1", megapixel_target: float = 0.0, width: int = 0, height: int = 0) -> ImagePlan:
    """A legal canvas for a family. megapixel_target 0 = the family's native size; an explicit
    width and height win over aspect and megapixels (rounded to 32)."""
    if family not in FAMILIES:
        raise ValueError("unknown family %r, use one of: %s" % (family, ", ".join(FAMILIES)))
    fam = FAMILIES[family]
    if width and height:
        w, h = round_to(width), round_to(height)
        name = closest_aspect(w, h)
    else:
        if family == "h3-video still" and not (megapixel_target and megapixel_target > 0):
            # the video model's own canvas: 768 on the short edge, capped at 768x1344 of area
            from . import h3_grid as video_grid
            aw, ah = parse_aspect(ASPECTS.get(aspect, aspect) if isinstance(aspect, str) else aspect)
            w, h = video_grid.adapt_canvas(aw, ah)
        else:
            target = megapixel_target if megapixel_target and megapixel_target > 0 else fam.native_mp
            w, h = size_for(aspect, target)
        name = aspect if isinstance(aspect, str) and aspect in ASPECTS else closest_aspect(w, h)
    mp = megapixels(w, h)
    warnings = []
    if mp < fam.min_mp * 0.9:
        warnings.append("%.1f MP is below the useful range of %s (about %g to %g MP): expect soft detail." % (mp, fam.title, fam.min_mp, fam.max_mp))
    if mp > fam.max_mp * 1.1:
        warnings.append("%.1f MP is above the useful range of %s (about %g to %g MP): expect repeats and a lot of memory." % (mp, fam.title, fam.min_mp, fam.max_mp))
    if (width and height) and (w, h) != (width, height):
        warnings.append("%dx%d was rounded to %dx%d (multiples of %d)." % (width, height, w, h, MULTIPLE))
    return ImagePlan(family, w, h, name, mp, warnings)


# ───────────────────────────────────────────────────────────── crop regions and grids
@dataclass(frozen=True)
class Region:
    """A rectangle of a picture, in its own pixels, plus the size the crop is worked at."""
    x: int
    y: int
    w: int
    h: int
    image_w: int
    image_h: int
    work_w: int = 0
    work_h: int = 0

    def text(self) -> str:
        out = "region %dx%d at (%d, %d) of %dx%d" % (self.w, self.h, self.x, self.y, self.image_w, self.image_h)
        if self.work_w and (self.work_w, self.work_h) != (self.w, self.h):
            out += ", worked at %dx%d (x%.2f, %.1f MP)" % (self.work_w, self.work_h, self.work_w / self.w, megapixels(self.work_w, self.work_h))
        return out


def region_for(box, image_size, pad: float = 1.25, aspect=None, min_side: int = 256, megapixel_target: float = 0.0,
               multiple: int = MULTIPLE) -> Region:
    """A crop region around a box (x, y, w, h), grown by `pad`, optionally forced to an aspect ratio,
    kept inside the picture. The working size is the region scaled to `megapixel_target` (0 = its own
    pixels), with sides rounded to `multiple`; the region itself is adjusted so both share one shape.
    """
    iw, ih = int(image_size[0]), int(image_size[1])
    bx, by, bw, bh = (float(v) for v in box)
    if bw <= 0 or bh <= 0:
        raise ValueError("the box is empty")
    cx, cy = bx + bw / 2.0, by + bh / 2.0
    w, h = max(bw * pad, float(min_side)), max(bh * pad, float(min_side))
    if aspect:
        aw, ah = parse_aspect(ASPECTS.get(aspect, aspect) if isinstance(aspect, str) else aspect)
        ratio = aw / ah
        if w / h < ratio:
            w = h * ratio
        else:
            h = w / ratio
    # never larger than the picture; keep the shape when it has to shrink
    scale = min(1.0, iw / w, ih / h)
    w, h = w * scale, h * scale
    # the working size decides the final shape: make the region match it exactly
    if megapixel_target and megapixel_target > 0:
        work_w, work_h = fit_to_megapixels(int(round(w)), int(round(h)), megapixel_target, multiple)
    else:
        work_w, work_h = round_to(w, multiple), round_to(h, multiple)
    shape = work_w / work_h
    if w / h > shape:
        w = h * shape
    else:
        h = w / shape
    w, h = max(1, min(iw, int(round(w)))), max(1, min(ih, int(round(h))))
    x = int(round(min(max(0.0, cx - w / 2.0), iw - w)))
    y = int(round(min(max(0.0, cy - h / 2.0), ih - h)))
    return Region(x, y, w, h, iw, ih, work_w, work_h)


def grid_cells(image_size, rows: int, cols: int, trim: float = 0.0):
    """Cells of a rows x cols sheet as (x, y, w, h), read left to right, top to bottom. `trim` removes
    that fraction of a cell from each of its sides (to drop gutters). Every cell has the same size."""
    iw, ih = int(image_size[0]), int(image_size[1])
    if rows < 1 or cols < 1:
        raise ValueError("rows and columns start at 1")
    if not 0.0 <= trim < 0.45:
        raise ValueError("trim is a fraction of the cell between 0 and 0.45")
    cw, ch = iw / cols, ih / rows
    w, h = int(cw * (1 - 2 * trim)), int(ch * (1 - 2 * trim))
    if w < 1 or h < 1:
        raise ValueError("the sheet is too small for %d x %d cells" % (rows, cols))
    cells = []
    for r in range(rows):
        for c in range(cols):
            x = int(round(c * cw + (cw - w) / 2.0))
            y = int(round(r * ch + (ch - h) / 2.0))
            cells.append((min(x, iw - w), min(y, ih - h), w, h))
    return cells
