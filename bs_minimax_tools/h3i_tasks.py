# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Task presets for MiniMax H3-Image: for each still-image job, the prompt in both of its forms and the wiring.

Every preset gives:
  instruction   one short sentence. Feed it to the prompt enhancer, or use it as it is with an adapter
                trained on short instructions (the character-swap LoRA).
  brief         the finished prompt for the model with the enhancer OFF: a caption for text to image, the
                three-part edit paragraph when pictures are wired.
  pictures      what goes into image_1, image_2, ... (image_1 is <Picture 1>, the picture being edited).

The user supplies three short strings: `subject` (who or what the task acts on), `target` (what it
becomes, what is added, the new place or look) and `detail` (placement, the action, how it is worn).

`origin` says where a recipe comes from: "official template" (ComfyUI's own workflow), "studio practice"
(used in Bone-Studio's production pipeline), "validated" (run on GPU by Bone-Studio with the studio recipe)
or "starting point" (derived from the official grammar).

Pure Python, no torch and no ComfyUI imports.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from . import h3i_grammar as G
from . import h3i_grid as IG
from .h3_grammar import _one_line

R = G.ImageRef


@dataclass
class ImageTaskContext:
    subject: str = ""
    target: str = ""
    detail: str = ""
    style: str = ""
    texts: str = ""        # lines of 'TEXT | where | style | what' for text that must appear
    aspect: str = ""       # optional canvas ratio the task should mention in its wiring


@dataclass
class ImageTaskResult:
    name: str
    instruction: str
    brief: str
    pictures: list
    family: str = "h3-image"
    megapixels: float = 0.0          # 0 = the family's native size
    aspect: str = ""                 # "" = the picture's own shape, or free
    enhancer: str = "either"         # "on", "off", "either"
    lora: str = ""
    canvas: str = "follow"           # "follow" image_1, or "explicit" width and height
    tips: list = field(default_factory=list)
    origin: str = "starting point"
    refs: list = field(default_factory=list)

    def wiring_text(self) -> str:
        fam = IG.FAMILIES[self.family]
        mp = self.megapixels or fam.native_mp
        lines = ["%s  |  %s" % (self.name, fam.title)]
        if self.pictures:
            lines += ["- picture_%d = <Picture %d>: %s" % (i, i, text) for i, text in enumerate(self.pictures, start=1)]
        else:
            lines.append("- no pictures: text to image")
        if self.canvas == "explicit" or not self.pictures:
            shape = (" at %s" % self.aspect) if self.aspect else ""
            lines.append("- canvas: set width and height yourself (BS H3 Image Plan, %g MP%s)" % (mp, shape))
        else:
            lines.append("- canvas: the picture to edit, scaled to %g MP and to multiples of 32 (BS H3 Image Prepare)" % mp)
        lines.append("- sampling: " + fam.settings_text())
        if self.pictures:
            lines.append("- seed: any except the one that generated the picture you are editing")
        if self.lora:
            lines.append("- LoRA: %s at strength 1" % self.lora)
        lines.append("- prompt enhancer: " + {
            "on": "ON. Feed it the instruction; the brief shown here is what a good answer looks like.",
            "off": "OFF. Use the instruction as the prompt.",
            "either": "optional. Enhancer on: feed it the instruction. Enhancer off: use the brief as the prompt."}[self.enhancer])
        if self.tips:
            lines += ["", "Tips:"] + ["- " + t for t in self.tips]
        if self.pictures and self.canvas == "follow":
            lines += ["", "Every edit redraws the whole frame: put all the changes in one pass (chained edits drift), or work on a crop and paste it back."]
        lines += ["", {"official template": "From ComfyUI's official workflow template or tutorial.",
                       "studio practice": "Bone-Studio production practice.",
                       "validated": "Validated on GPU by Bone-Studio with the studio recipe.",
                       "starting point": "Starting point: built from the official prompt grammar; tune it on your shot."}[self.origin]]
        return "\n".join(lines)


def _s(text: str, default: str) -> str:
    return _one_line(text).rstrip(".") or default


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def _the(text: str) -> str:
    """'red taxi' -> 'the red taxi', keeping an existing determiner."""
    out = G._article(text)
    return out[:1].lower() + out[1:] if out else out


def _placed(text: str) -> str:
    """'the street by the bookshop' -> 'in the street by the bookshop'; a phrase that already says how ('sitting at...', 'on a...') is kept."""
    first = text.split(" ", 1)[0].lower() if text else ""
    return ("in " + text) if first in ("the", "a", "an", "this", "that", "his", "her", "their", "our", "my", "your") else text


def _edit(name, ctx, refs, overview, details, instruction, pictures, **kw) -> ImageTaskResult:
    refs = G.assign(list(refs))
    return ImageTaskResult(name, instruction, G.build_edit_brief(refs, overview, details), pictures, refs=refs, **kw)


# ───────────────────────────────────────────────────────────── text to image
def _t2i(ctx):
    subject = _s(ctx.subject, "a lighthouse keeper pouring tea from a dented kettle")
    setting = _s(ctx.target, "inside a round stone room with a spiral stair and a rain-streaked window")
    detail = _s(ctx.detail, "medium shot from slightly below, soft lamp light from the left, deep shadows on the far wall")
    style = _s(ctx.style, "a 35mm colour photograph with natural grain and shallow depth of field")
    brief = G.build_caption(subject, setting, detail, "", style, "", ctx.texts, "", no_text=not ctx.texts.strip())
    instruction = "%s, %s. %s. %s." % (_cap(subject), setting, _cap(detail), _cap(style))
    return ImageTaskResult("text to image", instruction, brief, [], aspect=ctx.aspect, enhancer="either", origin="official template", tips=[
        "The enhancer also picks the aspect ratio: read it back with BS H3 Image Parse Enhanced.",
        "Content first, style last. Name what is visible; mood words alone do little.",
        "16 MP is native. 8 MP is the fast look; below that is too small for this model."])


def _poster(ctx):
    subject = _s(ctx.subject, "a jazz festival poster with a saxophone player in silhouette")
    layout = _s(ctx.target, "the figure fills the lower two thirds, the title block sits in the top third, a thin footer band runs along the bottom")
    style = _s(ctx.style, "flat two-colour screen print, cream paper, deep blue and vermilion inks, visible halftone")
    texts = ctx.texts.strip() or "BLUE HOUR | across the top third | tall condensed capitals | title\n12 to 14 July, Old Harbour | in the footer band | small wide-spaced capitals | footer line"
    brief = G.build_caption(subject, "", layout, "", style, "", texts, _one_line(ctx.detail))
    quoted = "; ".join('"%s"' % line.split("|")[0].strip() for line in texts.splitlines() if line.strip())
    instruction = "%s. Layout: %s. Exact text: %s. %s." % (_cap(subject), layout, quoted, _cap(style))
    return ImageTaskResult("poster / typography", instruction, brief, [], aspect=ctx.aspect or "3:4", enhancer="either", origin="official template", tips=[
        "Give every piece of text exactly, in double quotes, and say where it sits and how it is set.",
        "Treat it as a designed page: name each block (title, subtitle, hero image, footer) and what it holds.",
        "Long or small text needs the pixels: stay at 16 MP."])


def _storyboard(ctx):
    panels = [p.strip() for p in (ctx.detail or "").splitlines() if p.strip()] or [
        "a wide shot of a courier on a bicycle crossing an empty square at dawn",
        "a medium shot of the courier braking in front of a blue door, a parcel under one arm",
        "a close-up of a gloved hand pressing a brass doorbell",
        "an over-the-shoulder shot of the blue door opening onto a dark hallway"]
    n = len(panels)
    cols = {1: 1, 2: 2, 3: 3, 4: 2, 5: 3, 6: 3, 7: 4, 8: 4, 9: 3}.get(n, int(math.ceil(math.sqrt(n))))
    rows = int(math.ceil(n / cols))
    who = _s(ctx.subject, "")
    style = _s(ctx.style, "consistent cinematic photography, the same light and colour grade in every panel")
    head = ("A storyboard sheet laid out as a grid of %d row%s and %d column%s of equal panels separated by thin white gutters, "
            "read left to right and top to bottom" % (rows, "s" if rows != 1 else "", cols, "s" if cols != 1 else ""))
    body = []
    for i, text in enumerate(panels):
        body.append("The panel in row %d, column %d shows %s." % (i // cols + 1, i % cols + 1, _one_line(text).rstrip(".")))
    tail = "Every panel has the same aspect ratio and shows %s. %s. No captions, numbers or lettering." % (
        ("the same person, <Subject 1>," if who else "the same people and place"), _cap(style))
    pictures, refs = [], []
    if who:
        refs = G.assign([R("character", who, keeps="identity, face, hair and clothing",
                           changes="it appears once in each panel, in the pose that panel asks for")])
        brief = " ".join([G.definition(refs[0]), "The target image is " + head[:1].lower() + head[1:] + ".", G.relationship(refs[0])] + body + [tail])
        pictures = ["the character, full body if possible (%s)" % who]
    else:
        brief = " ".join([head + "."] + body + [tail])
    instruction = "A %d x %d storyboard grid (rows x columns)%s: %s. %s." % (
        rows, cols, (" of the character in <Picture 1>" if who else ""), "; ".join(_one_line(p).rstrip(".") for p in panels), _cap(style))
    return ImageTaskResult("storyboard grid (keyframes)", instruction, brief, pictures, aspect=ctx.aspect or "16:9", canvas="explicit",
                           enhancer="either", refs=refs, tips=[
        "Say the rows and the columns in words; a bare '2 x 3' is ambiguous to the model.",
        "Cut the sheet with BS H3 Image Split Grid: each panel becomes a keyframe for FL2VA or a reference for Ref2VA.",
        "At 16 MP a 2 x 2 sheet gives four panels of about 4 MP each, far above what the video model needs."])


def _first_frame(ctx):
    subject = _s(ctx.subject, "a woman in a yellow raincoat standing at a tram stop, looking down the track")
    setting = _s(ctx.target, "on a wet cobbled street at blue hour, shop windows glowing behind her")
    detail = _s(ctx.detail, "wide shot at eye level, she stands on the left third with open space to the right for the tram to enter")
    style = _s(ctx.style, "a film still, anamorphic lens, soft practical light, no motion blur")
    brief = G.build_caption(subject, setting, detail, "", style, "", "", "", no_text=True)
    instruction = "%s, %s. %s. %s." % (_cap(subject), setting, _cap(detail), _cap(style))
    return ImageTaskResult("video first frame", instruction, brief, [], aspect=ctx.aspect or "16:9", megapixels=8.0, enhancer="either", tips=[
        "Compose for what happens next: leave room in the frame for the action and the camera move.",
        "No motion blur and no speed lines: the video model starts from a sharp, still moment.",
        "Bring it to the video canvas with a Lanczos resize to the width and height of BS H3 Plan, cropping to fill: 16:9 here is 5472x3072 against 1344x768, not exactly the same shape.",
        "8 MP is plenty for a first frame: the video model sees it scaled down. Keep a 16 MP version for the hi-res pass."])


# ───────────────────────────────────────────────────────────── edits of one picture
def _replace(ctx):
    subject, target = _the(_s(ctx.subject, "vintage yellow taxi")), _s(ctx.target, "a pastel pink ice-cream truck with a scalloped awning and a glowing service window")
    detail = _s(ctx.detail, "sitting in the same side profile at the curb")
    refs = [R("edit base", "everything except %s" % subject, keeps="layout, objects, framing and light",
              changes="the ground and the surfaces next to the new element take its contact shadow and reflections")]
    details = "%s, %s. It stands at the same place, scale and perspective as the element it replaces, lit by the scene's own light." % (_cap(target), detail)
    return _edit("replace object", ctx, refs, "shows <Subject 1> with %s where %s of <Picture 1> stood" % (target, subject), details,
                 G.short_instruction("replace", subject, target, detail), ["the picture to edit"], origin="official template",
                 tips=["Name the thing to replace by what is visible and where it is; 'the car' is ambiguous if there are two.",
                       "Say the pose or angle of the new element ('in the same side profile'), or it may turn."])


def _add(ctx):
    target = _s(ctx.target, "a small brown terrier sitting upright")
    detail = _s(ctx.detail, "on the pavement to the left of the bench, looking at the camera")
    refs = [R("edit base", "", keeps="objects, framing and light",
              changes="the area around the new element takes its contact shadow and occlusion")]
    details = "%s %s, at a believable scale, in the scene's perspective and lit from the same direction as everything else." % (_cap(target), detail)
    return _edit("add object", ctx, refs, "shows <Subject 1> with %s added" % target, details,
                 G.short_instruction("add", "", target, detail), ["the picture to edit"],
                 tips=["Placement is the whole job: say on what it rests, beside what, and facing where.",
                       "To add something specific, wire it as a second picture and use 'product on location' or 'multi-reference composition'."])


def _remove(ctx):
    subject = _the(_s(ctx.subject, "parked scooter on the right"))
    behind = _s(ctx.detail, "the wall and the pavement")
    refs = [R("edit base", "everything except %s" % subject, keeps="objects, framing and light", changes="the area it covered is completed")]
    details = "Where it stood, %s continue unbroken, with the same texture, perspective and light, and no shadow left behind." % behind
    return _edit("remove object", ctx, refs, "shows <Subject 1> with %s of <Picture 1> gone" % subject, details,
                 G.short_instruction("remove", subject, "", "so that %s continue where it stood" % behind), ["the picture to edit"],
                 tips=["Describe what is revealed, not the absence: the model paints what you name.",
                       "Mention its shadow and reflection too if they are large."])


def _background(ctx):
    subject = _the(_s(ctx.subject, "woman in the grey suit"))
    target = _s(ctx.target, "a sunlit greenhouse full of tall ferns")
    detail = _s(ctx.detail, "glass roof overhead, a gravel path behind her, light coming from the upper left")
    refs = [R("edit base", subject, keeps="identity, pose, clothing, framing and scale",
              changes="its edge light, colour cast and contact shadow follow the new setting")]
    details = "The setting is %s: %s. It shares the perspective and focal length of <Subject 1>, with one consistent light direction." % (target, detail)
    return _edit("background swap", ctx, refs, "shows <Subject 1> in %s" % target, details,
                 G.short_instruction("background", subject, target, detail), ["the picture to edit"],
                 tips=["State the light direction of the new place so the subject can be relit to match.",
                       "For an exact location, wire its photo as <Picture 2> and use 'character in a photographed place'."])


def _relight(ctx):
    target = _s(ctx.target, "a clear night lit by a full moon and two warm street lamps")
    detail = _s(ctx.detail, "cool blue fill from above, warm pools of light on the ground, windows glowing from inside")
    refs = [R("edit base", "", keeps="objects, poses, materials and framing",
              changes="its light, shadows, reflections and colour temperature change")]
    details = "The light is %s: %s. Shadows, highlights and reflections on every surface follow that light." % (target, detail)
    return _edit("relight / time of day", ctx, refs, "shows <Subject 1> relit as %s" % target, details,
                 G.short_instruction("relight", "", target, detail), ["the picture to edit"], origin="official template",
                 tips=["One short sentence keeps the composition best ('change the lighting to night time').",
                       "Name the sources: where the light comes from, its colour and how hard it is."])


def _restyle(ctx):
    target = _s(ctx.target or ctx.style, "a gouache illustration with flat shapes, visible brush texture and a limited warm palette")
    detail = _s(ctx.detail, "outlines are soft, shadows are single flat tones")
    refs = [R("edit base", "", keeps="composition, elements, poses and placement", changes="its rendering changes to the new medium")]
    details = "The whole picture is rendered as %s; %s." % (target, detail)
    return _edit("restyle", ctx, refs, "shows <Subject 1> redrawn as %s" % target, details,
                 G.short_instruction("restyle", "", target, detail), ["the picture to edit"],
                 tips=["Describe the medium by what one sees: line, texture, palette, shading.",
                       "For the look of a specific image, use 'style from picture'."])


def _makeup(ctx):
    subject = _the(_s(ctx.subject, "woman facing the camera"))
    target = _s(ctx.target, "a matte deep-red lip and a thin black winged eyeliner")
    detail = _s(ctx.detail, "the liner ends in a short upward flick, the lip edge is crisp")
    refs = [R("edit base", subject, keeps="identity, bone structure, expression, skin texture, hair, pose and light",
              changes="the makeup on the face changes")]
    details = "The face wears %s; %s. The makeup follows the anatomy, pores and fine skin texture stay visible through it." % (target, detail)
    return _edit("digital makeup", ctx, refs, "shows <Subject 1> with %s" % target, details,
                 G.short_instruction("change", "the makeup of %s" % subject, target, detail), ["the picture to edit (a close or medium shot works best)"],
                 tips=["Work on a crop of the face at 8 MP, then paste it back (BS H3 Image Crop Region / Paste Back).",
                       "For wounds, ageing or prosthetics describe placement, size, colour and surface."])


def _restore(ctx):
    detail = _s(ctx.detail, "natural colour, neutral white balance")
    refs = [R("edit base", "", keeps="people, objects, poses, expressions and composition",
              changes="scratches, dust, noise, blur, compression blocks and colour cast are gone")]
    details = ("The picture reads as a clean, sharp photograph of the same moment: skin pores, hair strands and fabric weave are resolved "
               "naturally, edges are crisp without halos, %s." % detail)
    return _edit("restore / clean up", ctx, refs, "shows <Subject 1> as a clean, sharp photograph of the same moment", details,
                 "Restore <Picture 1>: remove scratches, noise and blur and recover natural detail, keeping every face and object as it is.",
                 ["the picture to restore"], enhancer="off", megapixels=8.0, origin="official template",
                 tips=["Faces drift first: keep the edit at the picture's own framing and compare against the source.",
                       "A small source is enlarged to the canvas before editing; 8 MP is a sensible target for old photos."])


def _upscale(ctx):
    detail = _s(ctx.detail, "natural skin texture, individual hair strands, crisp fabric weave and clean edges")
    light = (ctx.style or "").strip().rstrip(".")
    kept = ("The light and the atmosphere stay exactly as they are in <Picture 1>: %s. Keep that brightness, that contrast and those colours. " % light
            if light else "")
    text = ("Re-render <Picture 1> at full detail with the same people, objects, composition, colours and light. %sRemove noise, blur and "
            "compression artifacts and resolve %s. Keep every face and every piece of text exactly as it is." % (kept, detail))
    return ImageTaskResult("upscale (re-render)", text, text, ["the picture to enlarge"], megapixels=16.0, enhancer="off",
                           origin="official template", tips=[
        "The target megapixels of BS H3 Image Prepare decide the output size: the picture is enlarged first, then re-rendered.",
        "This invents new detail; it is not a pixel upscaler. The model reads the source at 2048 px on the short edge at most.",
        "For results above 20 MP, or to protect faces, cut regions with BS H3 Image Crop Region, re-render each and paste them back.",
        "A dark picture, or one with rain or mist, needs its light written in 'the light and atmosphere': without it the picture can come back as day.",
        "Compare with the source before delivering: small text and faces are where it drifts."])


def _inpaint(ctx):
    target = _s(ctx.target, "a tall brass floor lamp with a cream linen shade")
    detail = _s(ctx.detail, "standing on the wooden floor beside the armchair, switched on, casting a warm pool of light")
    refs = [R("edit base", "", keeps="objects, framing and light",
              changes="the area around the new element takes its contact shadow and occlusion")]
    details = "%s %s, in the scene's own perspective and light." % (_cap(target), detail)
    out = _edit("inpaint with a mask", ctx, refs, "shows <Subject 1> with %s added" % target, details,
                G.short_instruction("add", "", target, detail), ["the picture to edit"], origin="official template", tips=[
        "Wiring: VAE Encode the prepared picture -> Set Latent Noise Mask -> use that latent instead of the conditioning node's.",
        "The mask works on a 16 px grid: grow it about 16 px and feather it (BS H3 Image Inpaint Mask).",
        "Pixels outside the mask still pass through the VAE: composite the result over the original with BS H3 Image Paste Back.",
        "Describe what the area contains when finished, not what was there."])
    return out


def _text_edit(ctx):
    subject = _the(_s(ctx.subject, "shop sign above the door"))
    target = str(ctx.target).strip() or "PANADERIA LUNA"
    refs = [R("text / logo", subject, keeps="letterforms, colour, size and placement", changes="its wording changes")]
    details = "<Subject 1> now reads '%s'." % target
    return _edit("change on-image text", ctx, refs, "shows the same picture with new wording on <Subject 1>", details,
                 G.short_instruction("text", subject, '"%s"' % target, _one_line(ctx.detail)), ["the picture to edit"],
                 tips=["Give the complete new line, exactly as it must read, not just the changed word.",
                       "In an edit brief literal text goes in single quotes; in a short instruction or a caption, double quotes."])


def _outpaint(ctx):
    target = _s(ctx.target, "a wide 16:9 frame")
    detail = _s(ctx.detail, "the street continues to both sides with more shop fronts, parked bicycles and the same evening light")
    refs = [R("edit base", "", keeps="elements, scale relations and light",
              changes="its framing widens: the picture continues beyond its old edges")]
    details = "In the new areas %s." % detail
    return _edit("outpaint / reframe", ctx, refs, "shows <Subject 1> inside %s" % target, details,
                 G.short_instruction("extend", "", target, detail), ["the picture to extend"], canvas="explicit", aspect=ctx.aspect or "16:9",
                 tips=["Set width and height to the new shape; the picture itself goes in untouched.",
                       "Say what appears in the new areas, or they fill with a generic continuation."])


def _last_frame(ctx):
    target = _s(ctx.target, "the tram has arrived and its doors stand open, the woman has stepped forward with one foot on the step")
    detail = _s(ctx.detail, "their positions and poses move on to the later moment")
    refs = [R("edit base", "", keeps="people, objects, setting, light and lens", changes=detail)]
    details = "%s. The camera has not moved: same height, lens and framing." % _cap(target)
    return _edit("video last frame", ctx, refs, "shows the same scene as <Subject 1> a few seconds later", details,
                 "Show <Picture 1> a few seconds later: %s. Keep the same people, place, light and camera." % target,
                 ["the first frame of the shot"],
                 tips=["First and last frame go to FL2VA as <Picture 1> and <Picture 2>; the prompt then describes the path between them.",
                       "Change only what the shot can travel in its length: 5 seconds is a few steps, not a new location.",
                       "If the camera moves in the shot, say where it ends up instead of 'has not moved'."])


# ───────────────────────────────────────────────────────────── edits with reference pictures
def _style_from(ctx):
    detail = _s(ctx.detail, "its own subject matter is not used")
    refs = [R("edit base", "", keeps="composition, elements, poses and placement", changes="its rendering changes to that style"),
            R("style", "", relation="attribute transfer", applies_to="<Subject 1>", changes=detail)]
    return _edit("style from picture", ctx, refs, "shows <Subject 1> rendered in the style of <Subject 2>",
                 "Line quality, texture, palette and shading follow <Subject 2> across the whole picture.",
                 "Redraw <Picture 1> in the visual style of <Picture 2>, keeping the composition and every element of <Picture 1>.",
                 ["the picture to edit", "the style reference"],
                 tips=["Use relation 'weak reference' in a hand-built brief when you want inspiration rather than a match.",
                       "The style picture is seen at about 1 MP: pick one whose style reads at that size."])


def _char_swap(ctx):
    subject = _the(_s(ctx.subject, "red-haired woman in the dark high-collared jacket in the close foreground"))
    text = G.short_instruction("swap person", subject, "", _one_line(ctx.detail))
    return ImageTaskResult("character swap (LoRA)", text, text, ["the picture to edit", "the character to carry over"], megapixels=1.0,
                           enhancer="off", lora="h3_image_character_swap_v1.safetensors", origin="official template", tips=[
        "No prompt enhancer: the adapter was trained on short instructions. Keep the <Picture n> labels.",
        "Point at the person to swap by hair, clothes and position; add 'also update the reflection in the mirror' when there is one.",
        "1 MP is what the adapter's author tested; it also holds at 16 MP, with more memory and time.",
        "The reference is scaled internally; it only needs to be a reasonable, clear view of the character."])


def _char_scene(ctx):
    who = _s(ctx.subject, "the man with the grey beard and the green wool coat")
    target = _placed(_s(ctx.target, "sitting at a cafe terrace at dusk, stirring a small cup of coffee"))
    detail = _s(ctx.detail, "medium shot at table height, string lights out of focus behind him, warm light from a candle on the table")
    refs = [R("character", who)]
    return _edit("character in a new scene", ctx, refs, "shows <Subject 1> %s" % target, _cap(detail) + ".",
                 "Show the person from <Picture 1> %s. %s." % (target, _cap(detail)), ["the character reference"], canvas="explicit",
                 aspect=ctx.aspect, tips=[
        "Nothing is being edited here: set width and height yourself, or the canvas copies the reference picture.",
        "The place comes from your words here. If you have a photo of it, use 'character in a photographed place'.",
        "Identity work: prompt enhancer off, and references with 2048 px on the short edge (1024 is the floor).",
        "A full-body, evenly lit reference carries clothing best; a portrait carries the face best. Wire both if you have them.",
        "The same Subject may come from two pictures: declare the second with 'same picture as previous' off and describe it identically."])


def _char_place(ctx):
    who = _s(ctx.subject, "the woman with short silver hair in the navy boiler suit")
    place = _s(ctx.target, "the narrow street in front of the bookshop")
    detail = _s(ctx.detail, "she sits on the green bench reading a paperback, seen from across the street")
    refs = [R("character", who),
            R("environment", place, keeps="architecture, objects, framing and light",
              changes="it gains <Subject 1>, with a contact shadow and reflections where the figure touches it")]
    return _edit("character in a photographed place", ctx, refs, "shows <Subject 1> in <Subject 2>",
                 "%s. <Subject 1> is drawn at the scale and in the perspective of <Subject 2>, lit by its light." % _cap(detail),
                 "Put the person from <Picture 1> in the place shown in <Picture 2>. %s. Keep the place as it is." % _cap(detail),
                 ["the character reference", "the photo of the place"], canvas="explicit", aspect=ctx.aspect, tips=[
        "Give the canvas the place photo's shape: run <Picture 2> through BS H3 Image Prepare and take its width and height. "
        "Otherwise the canvas copies <Picture 1>, the character.",
        "Say where the figure stands or sits and what it touches; scale comes from that contact.",
        "Identity work: prompt enhancer off. A full-body reference keeps the clothes, a portrait keeps the face.",
        "To keep the place pixel-exact, paste the figure's area of the result back onto the place photo (BS H3 Image Paste Back)."])


def _outfit(ctx):
    subject = _the(_s(ctx.subject, "woman standing in the studio"))
    garment = _s(ctx.target, "long camel wool coat")
    detail = _s(ctx.detail, "worn open over what she already wears, falling to mid-calf")
    refs = [R("edit base", subject, keeps="identity, face, hair, pose, background and framing",
              changes="the clothing on the body changes to <Subject 2>"),
            R("garment", garment)]
    return _edit("outfit / try-on", ctx, refs, "shows <Subject 1> wearing <Subject 2>",
                 "<Subject 2> is %s; its folds and shadows follow the pose and the light of the scene." % detail,
                 G.short_instruction("dress", subject, "", detail), ["the person to dress", "the garment, alone on a plain background"],
                 origin="studio practice", tips=[
        "A packshot of the garment alone transfers best; cut the garment out of a photo with a person in it first.",
        "Identity work: prompt enhancer off. Outfit edits are where faces drift first; compare against the source.",
        "Say how it is worn (open, zipped, tucked in, sleeves rolled): fit is decided by the words, not by the picture.",
        "Several garments: fewer references per pass hold better. Dress the inner layers first, then the outer layer in a second edit."])


def _multi(ctx):
    who = _s(ctx.subject, "the woman with short silver hair")
    obj = _s(ctx.target, "the red enamel teapot")
    detail = _s(ctx.detail, "she stands behind the counter holding the teapot with both hands, medium shot, morning light from the window on the right")
    refs = [R("character", who), R("object", obj), R("environment", "")]
    return _edit("multi-reference composition", ctx, refs, "shows <Subject 1> with <Subject 2> in <Subject 3>", _cap(detail) + ".",
                 "Show the person from <Picture 1> with the object from <Picture 2> in the place from <Picture 3>: %s." % detail,
                 ["the character", "the object", "the place"], canvas="explicit", aspect=ctx.aspect, tips=[
        "Every picture adds tokens: BS H3 Image Encode reports how much each one weighs. Mark secondary ones as 'light'.",
        "Say who holds or touches what, and with which hand.",
        "Set width and height yourself; otherwise the canvas copies <Picture 1>."])


def _product(ctx):
    obj = _s(ctx.subject, "the amber glass perfume bottle")
    target = _placed(_s(ctx.target, "standing on a wet black slate slab with moss and small ferns around it"))
    detail = _s(ctx.detail, "low three-quarter view, soft overcast light from above, fine water droplets on the glass, shallow depth of field")
    refs = [R("object", obj, keeps="shape, proportions, colours, materials, label and markings")]
    return _edit("product on location", ctx, refs, "shows <Subject 1> %s" % target, _cap(detail) + ".",
                 "Show the product from <Picture 1> %s. %s. Keep its shape, label and colours exact." % (target, _cap(detail)),
                 ["the product, a clean packshot"], canvas="explicit", aspect=ctx.aspect, tips=[
        "Label text is the first thing to break: stay at 16 MP and keep the product large in frame.",
        "Prompt enhancer off for exact products: it may add things you did not ask for.",
        "For exact label fidelity finish with 'detail refine (crop)' on the label, using the packshot as the close-up reference."])


def _transfer(ctx):
    carrier = _the(_s(ctx.subject, "sofa"))
    donor = _the(_s(ctx.target, "armchair"))
    prop = _s(ctx.detail, "colour, material and finish")
    refs = [R("edit base", carrier, keeps="shape, proportions and position", changes="its %s change to those of <Subject 2>" % prop),
            R("material", donor, applies_to="<Subject 1>", changes="its own shape and surroundings are not used")]
    refs[1].keeps = prop
    out = _edit("colour / material transfer", ctx, refs, "shows <Subject 1> in the %s of <Subject 2>" % prop,
                "The new surface responds to the scene's own light: highlights, shading and folds stay where they were.",
                "Give %s in <Picture 1> the exact %s of %s in <Picture 2>. Change nothing else." % (carrier, prop, donor),
                ["the picture to edit", "the picture that lends the colour or material"],
                tips=["Never name the colour yourself ('dark green'): the visible reference decides it, a colour word competes with it.",
                      "Define the property, not the donor object, so its shape does not leak into the result."])
    return out


def _pose(ctx):
    subject = _the(_s(ctx.subject, "dancer in the white shirt"))
    donor = _s(ctx.target, "the figure")
    detail = _s(ctx.detail, "weight on the left leg, right arm raised above the head, chin lifted")
    refs = [R("edit base", subject, keeps="identity, face, hair, clothing, background and light", changes="its pose changes to that of <Subject 2>"),
            R("pose", donor, applies_to="<Subject 1>", changes="its own identity, clothing and background are not used")]
    return _edit("pose transfer", ctx, refs, "shows <Subject 1> in the pose of <Subject 2>",
                 "The new pose: %s. Clothing folds and shadows follow it." % detail,
                 "Put %s in <Picture 1> in the pose of the figure in <Picture 2>: %s. Keep identity, clothing and background." % (subject, detail),
                 ["the picture to edit", "the pose reference (a photo, a 3D mannequin or a drawing)"], origin="studio practice",
                 tips=["Describe the pose in words as well: the picture gives the shape, the words settle left/right and weight.",
                       "A neutral grey 3D mannequin works as a pose reference and lends no face or clothing."])


def _sheet(ctx):
    who = _s(ctx.subject, "the woman with short silver hair and the navy boiler suit")
    detail = _s(ctx.detail, "even, soft studio light")
    refs = [R("character", who, keeps="identity, face, hair, body proportions and clothing",
              changes="it is shown four times, each from a different angle, in a relaxed standing pose")]
    overview = ("is a character reference sheet of <Subject 1> on a plain light grey background, laid out as a grid of 1 row and 4 columns: "
                "front view, three-quarter view, side profile and back view")
    details = "Each view is full body, at the same scale, feet on the same baseline; %s. No text, labels or numbers." % detail
    return _edit("character sheet", ctx, refs, overview, details,
                 "Make a character reference sheet of the person in <Picture 1>: a grid of 1 row and 4 columns with front, three-quarter, side "
                 "and back views, full body, same scale, plain light grey background.",
                 ["the character"], canvas="explicit", aspect=ctx.aspect or "16:9", tips=[
        "Use the sheet, or its panels cut with BS H3 Image Split Grid, as appearance references for Ref2VA.",
        "Ref2VA reads only the first frame of each picture input and trims a sheet to fit: single views are safer than the whole sheet.",
        "State rows and columns in words."])


def _detail(ctx):
    part = _the(_s(ctx.subject, "metal button"))
    props = _s(ctx.target, "material, colour and finish")
    refs = [R("edit base", "everything except %s" % part, relation="fully preserved"),
            R("object", "%s in the centre" % part[4:] if part.startswith("the ") else part, new_picture=False,
              keeps="position, size, outline, angle and the direction of the light falling on it",
              changes="its %s change to those of <Subject 3>" % props),
            R("object", "%s shown in close-up" % (part[4:] if part.startswith("the ") else part), relation="attribute transfer",
              keeps=props, applies_to="<Subject 2>", changes="its own background, framing, angle and scale are not used")]
    return _edit("detail refine (crop)", ctx, refs, "shows the same crop with <Subject 2> rebuilt after <Subject 3>",
                 _one_line(ctx.detail),
                 "Rebuild %s in the centre of <Picture 1> with the exact %s of the one in <Picture 2>. Keep everything else in <Picture 1> untouched." % (part, props),
                 ["a crop of the finished picture around the detail", "a close-up of how the detail must look"], megapixels=8.0,
                 origin="studio practice", tips=[
        "Crop around the detail with BS H3 Image Crop Region, edit the crop, then BS H3 Image Paste Back: the rest of the picture is never resampled.",
        "Three Subjects from two pictures: the surroundings (kept), the detail in place (changed) and the close-up (lends only its look).",
        "Give each refine its own noise seed."])


PRESETS = {
    "text to image": _t2i,
    "poster / typography": _poster,
    "storyboard grid (keyframes)": _storyboard,
    "video first frame": _first_frame,
    "video last frame": _last_frame,
    "replace object": _replace,
    "add object": _add,
    "remove object": _remove,
    "background swap": _background,
    "relight / time of day": _relight,
    "restyle": _restyle,
    "style from picture": _style_from,
    "character swap (LoRA)": _char_swap,
    "character in a new scene": _char_scene,
    "character in a photographed place": _char_place,
    "character sheet": _sheet,
    "outfit / try-on": _outfit,
    "pose transfer": _pose,
    "multi-reference composition": _multi,
    "product on location": _product,
    "colour / material transfer": _transfer,
    "change on-image text": _text_edit,
    "outpaint / reframe": _outpaint,
    "digital makeup": _makeup,
    "detail refine (crop)": _detail,
    "restore / clean up": _restore,
    "upscale (re-render)": _upscale,
    "inpaint with a mask": _inpaint,
}
PRESET_NAMES = tuple(PRESETS)


def build_image_task(name: str, ctx: ImageTaskContext | None = None) -> ImageTaskResult:
    if name not in PRESETS:
        raise ValueError("unknown image task %r, use one of: %s" % (name, ", ".join(PRESET_NAMES)))
    return PRESETS[name](ctx or ImageTaskContext())
