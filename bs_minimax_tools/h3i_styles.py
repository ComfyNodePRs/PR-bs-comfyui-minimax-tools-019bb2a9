# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Style presets for the H3-Image prompt nodes: a menu of looks, each written as the visible traits the model can draw.

H3-Image renders clean, flat and modern unless the prompt names the look through what can be seen: the grain, the halation
around lights, the contrast, the colour of the film stock, the softness of old lenses. A preset is that sentence, ready.
The prompt nodes put it where the official grammar wants the style: last, after the content. Pure Python.
"""
from __future__ import annotations

from dataclasses import replace

NONE = "none (as the prompt writes it)"

# name on the menu -> what the picture looks like, as it would follow 'looks like'
PRESETS = {
    NONE: "",
    # ── film eras
    "1950s colour film noir (Technicolor)": (
        "a frame from a 1950s colour film noir shot on three-strip Technicolor: saturated reds, teals and ambers, deep inky shadows "
        "under hard low-key light, visible fine film grain, a soft glow of halation around lamps and bright highlights, and the gentle "
        "softness of vintage spherical lenses toward the edges"),
    "1950s black-and-white film noir": (
        "a frame from a 1950s black-and-white film noir on 35mm film: hard low-key light, deep black shadows, silvery highlights, "
        "visible film grain, slight halation around lamps, a faint vignette and the soft edges of vintage lenses"),
    "1950s Technicolor, bright studio look": (
        "a frame from a 1950s Technicolor studio picture: bright high-key lighting, rich saturated primary colours, smooth glowing "
        "skin, fine film grain and the soft rendering of vintage lenses"),
    "1960s 35mm colour film": (
        "a frame from a 1960s 35mm colour film: slightly faded warm colours, gentle contrast, visible film grain and soft vintage "
        "lens flare from bright lights"),
    "1970s 35mm film": (
        "a frame from a 1970s 35mm film: muted warm earthy colours, lifted soft blacks, heavy visible film grain, low contrast and "
        "warm halation around highlights"),
    "1980s 35mm film": (
        "a frame from a 1980s 35mm film: saturated colour with strong neon and practical lights, deep blacks, visible grain and "
        "glowing diffused highlights"),
    "16mm documentary film": (
        "a frame shot on 16mm documentary film: coarse visible grain, muted natural colour, soft contrast, slightly soft focus and "
        "available light"),
    "Super 8 home movie": (
        "a frame from a Super 8 home movie: heavy grain, warm faded colour, soft focus, light leaks at the edges and a slight "
        "vignette"),
    "modern digital cinema": (
        "a frame from a modern digital cinema camera: a natural filmic colour grade, soft highlight roll-off, shallow depth of "
        "field and very fine sensor grain"),
    # ── photography
    "1950s colour slide photograph": (
        "a 1950s colour slide photograph: vivid saturated colour with deep blue skies and warm reds, rich contrast, fine grain and "
        "the slightly soft corners of an old lens"),
    "mid-century black-and-white press photo": (
        "a mid-century black-and-white press photograph: direct flash on the subject, high contrast, coarse grain, dark falloff at "
        "the edges and slight motion softness"),
    "35mm colour negative photo": (
        "a 35mm colour negative photograph: warm natural skin tones, soft contrast, gentle highlight roll-off and visible fine "
        "film grain"),
    "large-format studio portrait": (
        "a large-format studio portrait photograph: shallow focus with a sharp plane of detail, smooth tonal gradation, soft "
        "directional key light and very fine grain"),
    # ── painted and drawn
    "oil painting": (
        "an oil painting on canvas: visible impasto brushstrokes, rich layered colour, soft painted edges and the texture of the "
        "canvas weave"),
    "watercolour illustration": (
        "a watercolour illustration: transparent washes, soft bleeding edges, visible paper texture and white paper left as "
        "highlights"),
    "gouache illustration": (
        "a gouache illustration: flat opaque shapes, visible brush texture, a limited warm palette and soft matte surfaces"),
    "ink and wash comic": (
        "an ink and wash comic panel: confident black ink outlines, grey wash shading, cross-hatching in the shadows and paper "
        "texture"),
    "mid-century illustrated poster": (
        "a mid-century illustrated poster: bold flat colour shapes, simplified forms, visible screen-print texture and slight "
        "misregistration of the inks"),
    # ── animation
    "stylised 3D animation": (
        "a frame from a stylised 3D animated feature: soft rounded forms, subsurface-lit skin, rich bounce light and clean "
        "cinematic depth of field"),
    "stop-motion clay animation": (
        "a frame from a stop-motion clay animation: handmade clay figures with visible fingerprints and tool marks, miniature sets "
        "and small practical lights"),
}

NAMES = tuple(PRESETS)

# The tasks whose prompt has its own style slot: there the preset takes that place instead of being added at the end.
STYLE_SLOT_TASKS = ("text to image", "poster / typography", "storyboard grid (keyframes)", "video first frame")

TOOLTIP = ("A ready look for the whole picture, written as what can be seen: grain, halation, contrast, the colour of the film, the "
           "softness of old lenses. It goes last in the prompt, where the official guide puts the style. 'none' leaves the prompt as it is.")
NOTES_TOOLTIP = ("Optional: your own words added to the style, as they would follow it: 'with rain on the windows', "
                 "'colours slightly faded'. Also works alone, with the preset on 'none'.")


def look(preset: str = NONE, notes: str = "") -> str:
    """The style words: the preset's traits, then the notes. '' when there is nothing to add."""
    if preset not in PRESETS:
        raise ValueError("unknown style preset %r. Use one of: %s." % (preset, ", ".join(NAMES)))
    notes = " ".join(str(notes or "").split()).strip().rstrip(".")
    base = PRESETS[preset]
    if base and notes:
        return "%s, %s" % (base, notes)
    return base or notes


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def sentence(preset: str = NONE, notes: str = "", edit: bool = True) -> str:
    """The sentence the prompt ends with: 'The whole target image looks like ...' for an edit, 'The image looks like ...' otherwise."""
    words = look(preset, notes)
    if not words:
        return ""
    return "%s looks like %s." % ("The whole target image" if edit else "The image", words)


def add(prompt: str, preset: str = NONE, notes: str = "", edit: bool = True) -> str:
    """The prompt with the style sentence at its end."""
    end = sentence(preset, notes, edit)
    prompt = (prompt or "").rstrip()
    if not end:
        return prompt
    return ("%s %s" % (prompt, end)).strip()


def styled_task(task, ctx, preset: str = NONE, notes: str = ""):
    """build_image_task with the style: in the style slot of the tasks that have one, as a closing sentence in the others."""
    from . import h3i_tasks as IT

    words = look(preset, notes)
    ctx = ctx or IT.ImageTaskContext()
    if not words:
        return IT.build_image_task(task, ctx)
    if task in STYLE_SLOT_TASKS:
        own = (ctx.style or "").strip().rstrip(".")
        return IT.build_image_task(task, replace(ctx, style=", ".join(x for x in (words, own) if x)))
    result = IT.build_image_task(task, ctx)
    result.brief = add(result.brief, preset, notes, edit=True)
    result.instruction = ("%s Make it look like %s." % (result.instruction.rstrip(), words)).strip()
    return result
