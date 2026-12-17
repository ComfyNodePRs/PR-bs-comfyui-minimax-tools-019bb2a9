# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Nodes for MiniMax H3-Image (and p-h3-image): canvas, prompt, references, and crop / grid / mask helpers.

They sit around ComfyUI core's MiniMaxH3ImageConditioning / PH3ImageConditioning, which do the encoding.
A BS_H3I_REFS value is a plain list of {"ref": ImageRef, "image": IMAGE or None, "light": bool}; an entry
without an image declares a second Subject that lives in the previous picture.
"""
from __future__ import annotations

from . import h3i_grammar as G
from . import h3i_grid as IG
from . import h3i_styles as S
from . import h3i_tasks as T

CATEGORY = "Bone-Studio/MiniMax H3 Image"
CAT_PLAN = CATEGORY + "/Plan"
CAT_PROMPT = CATEGORY + "/Prompt"
CAT_REFS = CATEGORY + "/References"
CAT_TOOLS = CATEGORY + "/Tools"
REFS = "BS_H3I_REFS"
REGION = "BS_H3I_REGION"
ASPECT_CHOICES = list(IG.ASPECTS)
ENCODE_FAMILIES = ("h3-image", "p-h3-image")
BACKENDS = ("core", "KJ Prompt Weight")
DETAILS = ("full", "light")


def _media():
    from . import h3i_media   # torch is only needed by the nodes that touch pixels
    return h3i_media


def refs_of(refs):
    """The ImageRef list of a chain, numbered. Works on copies: a chain is never changed by reading it."""
    import copy
    return G.assign([copy.copy(e["ref"]) for e in (refs or [])])


def images_of(refs):
    """image_1 .. image_N for the core node, in declaration order."""
    out = {}
    for e in refs or []:
        if e.get("image") is not None:
            out["image_%d" % (len(out) + 1)] = _media().lighten_reference(e["image"]) if e.get("light") else e["image"]
    return out


def make_entries(role, description, relation, keeps, changes, applies_to, detail, same_picture, image=None, previous=None):
    """Entries for one BS H3 Image Reference node. A batch of pictures becomes one entry per picture."""
    if role not in G.ROLES:
        raise ValueError("BS H3 Image Reference: unknown role '%s'. Use one of: %s." % (role, ", ".join(G.ROLES)))
    if relation != "auto" and relation not in G.RELATIONS:
        raise ValueError("BS H3 Image Reference: unknown relation '%s'. Use auto or one of: %s." % (relation, ", ".join(G.RELATIONS)))
    if same_picture:
        if image is not None:
            raise ValueError("BS H3 Image Reference: 'same picture as previous' declares another Subject inside the previous picture. "
                             "Disconnect the image, or switch the option off to add a new picture.")
        if not previous:
            raise ValueError("BS H3 Image Reference: 'same picture as previous' needs a reference before it in the chain.")
        if not str(description).strip():
            raise ValueError("BS H3 Image Reference: describe which element of the previous picture this Subject is.")
        return [{"ref": G.ImageRef(role, description, relation, keeps, changes, applies_to, new_picture=False), "image": None, "light": False}]
    if image is None:
        raise ValueError("BS H3 Image Reference: connect an image, or switch on 'same picture as previous'.")
    return [{"ref": G.ImageRef(role, description, relation, keeps, changes, applies_to), "image": image[i:i + 1], "light": detail == "light"}
            for i in range(int(image.shape[0]))]


def _core_node(family):
    try:
        from comfy_extras import nodes_minimax_h3 as core
    except Exception as exc:  # pragma: no cover - depends on the host ComfyUI
        raise RuntimeError("BS H3 Image Encode needs ComfyUI's MiniMax H3 nodes (ComfyUI 0.48 or newer): %s" % exc)
    return core.PH3ImageConditioning if family == "p-h3-image" else core.MiniMaxH3ImageConditioning


def _kj_node():
    """KJNodes' MiniMax H3 Prompt Weight: the core conditioning plus (word:1.3) weights and [a|b] blends, with the model it patches."""
    try:
        import nodes as comfy_nodes
        cls = comfy_nodes.NODE_CLASS_MAPPINGS.get("MiniMaxH3PromptWeight")
    except Exception:  # pragma: no cover - depends on the host ComfyUI
        cls = None
    if cls is None:
        raise RuntimeError("BS H3 Image Encode: backend 'KJ Prompt Weight' needs the node MiniMax H3 Prompt Weight from ComfyUI-KJNodes. "
                           "Install or update KJNodes, or set backend to core.")
    return cls


def _values(output, count):
    """The first `count` values of a V3 NodeOutput or a plain tuple."""
    values = output if isinstance(output, (tuple, list)) else getattr(output, "result", None)
    if values is None:
        values = getattr(output, "args", None)
    if values is None or len(values) < count:
        raise RuntimeError("unexpected result from the image conditioning node")
    return tuple(values[:count])


def kj_mode(images, vae, empty_image_until: float = 0.0):
    """The `mode` value MiniMax H3 Prompt Weight expects. Its picture slots start at image_0, which is <Picture 1>."""
    if images:
        ordered = {"image_%d" % i: tensor for i, tensor in enumerate(images.values())}
        return {"mode": "edit", "vae": vae, "images": ordered, "start_percent": 0.0, "end_percent": 1.0}
    if empty_image_until > 0:
        return {"mode": "text with empty image", "start_percent": 0.0, "end_percent": float(empty_image_until)}
    return {"mode": "text only"}


# ───────────────────────────────────────────────────────────── plan and prepare
class BSH3ImagePlan:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "family": (list(IG.FAMILY_NAMES), {"default": "h3-image", "tooltip": "h3-image: MiniMax H3-Image. p-h3-image: Pruna's distilled image model on the H3 video transformer. "
                                                                             "h3-video still: one frame from the video models (768 short edge)."}),
            "aspect": (ASPECT_CHOICES, {"default": "16:9"}),
            "megapixels": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 40.0, "step": 0.5,
                                     "tooltip": "0 = the model's native size (16 MP for H3-Image). 8 MP is the smallest size worth using, 32 MP the largest the studio runs. 1 MP = 1024 x 1024."}),
            "custom_width": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 32, "tooltip": "With custom_height: use this size instead, rounded to multiples of 32. 0 = follow aspect and megapixels."}),
            "custom_height": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 32}),
        }}

    RETURN_TYPES = ("INT", "INT", "FLOAT", "STRING", "STRING")
    RETURN_NAMES = ("width", "height", "megapixels", "aspect", "info")
    FUNCTION = "plan"
    CATEGORY = CAT_PLAN
    DESCRIPTION = ("A legal canvas for MiniMax H3-Image from an aspect ratio and a megapixel target: both sides in multiples of 32, "
                   "with the sampling settings of the chosen model written out. Feed width and height to BS H3 Image Encode.")

    def plan(self, family, aspect, megapixels, custom_width, custom_height):
        p = IG.plan(family, aspect, megapixels, custom_width, custom_height)
        return (p.width, p.height, round(p.megapixels, 2), p.aspect, p.text())


class BSH3ImagePrepare:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "The picture to edit."}),
            "megapixels": ("FLOAT", {"default": 16.0, "min": 0.25, "max": 40.0, "step": 0.5,
                                     "tooltip": "The size to edit at. 16 MP is the model's native size and what the official edit workflow uses; 8 MP is the smallest worth using."}),
            "aspect": (["keep"] + ASPECT_CHOICES, {"default": "keep", "tooltip": "'keep' leaves the picture's own shape; any other value crops or pads it to that ratio."}),
            "fit": (list(_FITS), {"default": "crop (fill)", "tooltip": "Only used when the aspect changes."}),
            "allow_upscale": ("BOOLEAN", {"default": True, "tooltip": "Off: a picture smaller than the target keeps its size (only snapped to multiples of 32)."}),
        }}

    RETURN_TYPES = ("IMAGE", "INT", "INT", "STRING")
    RETURN_NAMES = ("image", "width", "height", "info")
    FUNCTION = "prepare"
    CATEGORY = CAT_PLAN
    DESCRIPTION = ("Brings the picture you are going to edit to a megapixel target on the 32 px grid, like the official edit workflow "
                   "does, and returns the canvas size that goes with it. Wire the picture as the first reference and the size into BS H3 Image Encode.")

    def prepare(self, image, megapixels, aspect, fit, allow_upscale):
        M = _media()
        w0, h0 = M.image_size(image)
        out = M.prepare(image, megapixels, None if aspect == "keep" else aspect, fit, allow_upscale)
        w, h = M.image_size(out)
        info = "%dx%d (%.1f MP) -> %dx%d (%.1f MP, %s)" % (w0, h0, IG.megapixels(w0, h0), w, h, IG.megapixels(w, h), IG.closest_aspect(w, h))
        if IG.megapixels(w, h) < IG.FAMILIES["h3-image"].min_mp * 0.9:
            info += "\nBelow 8 MP is too small for H3-Image: edit at 8 MP or more, 16 MP when the result matters."
        info += "\n" + IG.SEED_RULE
        return (out, w, h, info)


_FITS = ("crop (fill)", "pad (letterbox)", "stretch")


# ───────────────────────────────────────────────────────────── references
class BSH3ImageReference:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "role": (list(G.ROLES), {"default": "edit base",
                                         "tooltip": "What this picture is for. 'edit base' is the picture being edited and must come first. The others bring a character, an object, "
                                                    "a garment, a place, text or a logo, or only a property (style, palette, lighting, pose, layout, material)."}),
                "description": ("STRING", {"default": "", "multiline": False,
                                           "tooltip": "Which element of the picture this is, e.g. 'the woman with short silver hair'. Empty = everything in the picture."}),
                "relation": (["auto"] + list(G.RELATIONS), {"default": "auto",
                                                            "tooltip": "How it reaches the result: fully preserved, partially preserved (say what stays and what changes), "
                                                                       "attribute transfer (only a property moves onto something else) or weak reference. 'auto' follows the role."}),
                "keeps": ("STRING", {"default": "", "multiline": False, "tooltip": "What stays (partially preserved) or the property that is transferred, e.g. 'identity, face, hair and clothing'."}),
                "changes": ("STRING", {"default": "", "multiline": False, "tooltip": "What changes, as a clause, e.g. 'its pose and lighting follow the target image'."}),
                "applies_to": ("STRING", {"default": "", "multiline": False, "tooltip": "For attribute transfer and weak reference: what receives it, e.g. '<Subject 1>' or 'the sofa'."}),
                "detail": (list(DETAILS), {"default": "full",
                                           "tooltip": "'light' shrinks the picture so the model encodes it at its minimum size: a quarter of the tokens. For secondary references."}),
                "same_picture_as_previous": ("BOOLEAN", {"default": False,
                                                         "tooltip": "On: this is a second Subject inside the previous picture (no image connected), e.g. the dog next to the woman."}),
            },
            "optional": {
                "refs": (REFS, {"tooltip": "Previous references in the chain."}),
                "image": ("IMAGE", {"tooltip": "The picture. A batch adds one <Picture> per image with the same role."}),
            },
        }

    RETURN_TYPES = (REFS, "STRING")
    RETURN_NAMES = ("refs", "label_map")
    FUNCTION = "add"
    CATEGORY = CAT_REFS
    DESCRIPTION = ("Declares one reference picture for MiniMax H3-Image and what it is for. Chain them: the first is <Picture 1>, the "
                   "picture being edited. BS H3 Image Edit Brief writes the prompt from the chain and BS H3 Image Encode wires the pictures in the same order.")

    def add(self, role, description, relation, keeps, changes, applies_to, detail, same_picture_as_previous, refs=None, image=None):
        out = list(refs or []) + make_entries(role, description, relation, keeps, changes, applies_to, detail, same_picture_as_previous, image, refs)
        return (out, G.label_map_text(refs_of(out)))


class BSH3ImageLabelMap:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"refs": (REFS,)}}

    RETURN_TYPES = ("STRING", "INT")
    RETURN_NAMES = ("label_map", "pictures")
    FUNCTION = "show"
    CATEGORY = CAT_REFS
    DESCRIPTION = "Lists every declared reference with its input slot and the <Picture> and <Subject> labels to use in the prompt."

    def show(self, refs):
        numbered = refs_of(refs)
        return (G.label_map_text(numbered), G.picture_count(numbered))


class BSH3ImageEncode:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP", {"tooltip": "The MiniMax text encoder (CLIPLoader, type minimax). p-h3-image has its own."}),
                "family": (list(ENCODE_FAMILIES), {"default": "h3-image"}),
                "width": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 32, "tooltip": "0 with height 0 = the first picture's size, or the model's default without pictures."}),
                "height": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 32}),
                "strict": ("BOOLEAN", {"default": False, "tooltip": "Stop with an error when the prompt names a picture that is not wired, instead of only reporting it."}),
                "backend": (list(BACKENDS), {"default": "core",
                            "tooltip": "core: ComfyUI's own conditioning node. KJ Prompt Weight: the same conditioning through KJNodes' MiniMax H3 Prompt Weight, which "
                                       "also reads (word:1.3) weights and [a|b] blends in the prompt; connect the model and use the model output."}),
                "weight_strength": ("FLOAT", {"default": 1.0, "min": -4.0, "max": 4.0, "step": 0.05, "tooltip": "KJ Prompt Weight only: multiplier on the weights written in the prompt."}),
                "empty_image_until": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                                "tooltip": "KJ Prompt Weight, text to image only: adds an empty picture's vision tokens for this first part of the sampling, "
                                                           "which softens the hard text-to-image look. 0.25 is the first two of six steps. 0 = off."}),
                # Last on purpose: a workflow saved when the prompt was a socket only keeps its other values in place.
                "prompt": ("STRING", {"default": "", "multiline": True,
                                      "placeholder": "The prompt. Type it here or connect a text.\n\nA picture: who or what, where, the framing, the light, the look.\n"
                                                     "An edit: what changes in <Picture 1> and what stays.",
                                      "tooltip": "Type it here or connect a text (H3 Image Caption, H3 Image Task Prompt, an enhancer's caption). "
                                                 "It goes to the model as written. <Picture 1> is picture_1 of the references."}),
            },
            "optional": {
                "vae": ("VAE", {"tooltip": "The image VAE. Without it the pictures only reach the text encoder and are not anchored as reference latents."}),
                "refs": (REFS, {"tooltip": "The reference pictures, from H3 Image MultiReference. Leave empty for text to image."}),
                "model": ("MODEL", {"tooltip": "Needed by the KJ Prompt Weight backend, which patches it. With the core backend it passes through untouched."}),
            },
        }

    RETURN_TYPES = ("MODEL", "CONDITIONING", "CONDITIONING", "LATENT", "STRING", "STRING")
    RETURN_NAMES = ("model", "positive", "negative", "latent", "label_map", "info")
    FUNCTION = "encode"
    CATEGORY = CAT_REFS
    DESCRIPTION = ("Encodes an H3-Image prompt with its reference pictures, wiring each picture into its slot, through ComfyUI's own "
                   "conditioning node or through KJNodes' MiniMax H3 Prompt Weight. Returns the positive, the zeroed negative these "
                   "distilled models expect, and the empty latent. Checks the prompt against the wiring and reports what each picture "
                   "weighs in tokens, with the sampling recipe.")

    def encode(self, clip, prompt, family, width, height, strict, backend="core", weight_strength=1.0, empty_image_until=0.0,
               vae=None, refs=None, model=None):
        numbered = refs_of(refs)
        images = images_of(refs)
        M = _media()
        sizes = [M.image_size(t) for t in images.values()]
        canvas = (int(width), int(height)) if width and height else IG.default_canvas(sizes[0] if sizes else None, family)
        lint = G.lint_image_prompt(prompt, pictures=len(images), family=family, canvas=canvas)
        if strict and not lint.ok:
            raise ValueError("BS H3 Image Encode: the prompt does not match the wiring.\n" + lint.text())
        if backend == "KJ Prompt Weight":
            if family != "h3-image":
                raise ValueError("BS H3 Image Encode: the KJ Prompt Weight backend is for h3-image. Set backend to core for p-h3-image.")
            if model is None:
                raise ValueError("BS H3 Image Encode: connect the model when backend is KJ Prompt Weight. It returns the patched model to sample with.")
            output = _kj_node().execute(model, clip, prompt, float(weight_strength), int(width), int(height), kj_mode(images, vae, empty_image_until))
            model, positive, latent = _values(output, 3)
        else:
            output = _core_node(family).execute(clip, prompt, int(width), int(height), vae=vae, images=images or None)
            positive, latent = _values(output, 2)
        fam = IG.FAMILIES[family]
        info = [lint.text(), IG.budget(canvas, sizes, family).text(), "conditioning: " + ("MiniMax H3 Prompt Weight (KJNodes)" if backend != "core" else fam.conditioning)]
        info += ["sampling, studio: " + IG.STUDIO_SAMPLING, "sampling, official template: KSampler, 6 steps, CFG 1, euler + simple"] if family == "h3-image" \
            else ["sampling: " + fam.settings_text()]
        if images:
            info.append(IG.SEED_RULE)
            if vae is None:
                info.append("No VAE connected: the pictures are seen by the text encoder only.")
        return (model, positive, M.zero_conditioning(positive), latent, G.label_map_text(numbered) if numbered else "no pictures: text to image", "\n".join(info))


# ───────────────────────────────────────────────────────────── prompt
def _check(prompt, pictures, family="h3-image", canvas=None):
    return G.lint_image_prompt(prompt, pictures=pictures, family=family, canvas=canvas).text()


def _style_inputs():
    """The style menu and the free style words, on every H3-Image prompt node."""
    return {"style_preset": (list(S.NAMES), {"default": S.NONE, "tooltip": S.TOOLTIP}),
            "style_notes": ("STRING", {"default": "", "multiline": False, "placeholder": "Optional: with rain on the windows",
                                       "tooltip": S.NOTES_TOOLTIP})}


class BSH3ImageCaption:
    @classmethod
    def INPUT_TYPES(cls):
        def s(tip, example, multiline=False):
            return ("STRING", {"default": "", "multiline": multiline, "tooltip": tip, "placeholder": example})

        return {"required": {
            "subject": s("Who or what, and what they are doing. The only field that cannot stay empty.",
                         "Who or what, and what they are doing:\na lighthouse keeper pouring tea from a dented kettle", True),
            "setting": s("Where it is. Optional.", "inside a round stone room with a spiral stair"),
            "composition": s("Framing and layout: shot size, camera height, where each thing sits in the frame. Optional.", "medium shot from slightly below"),
            "lighting": s("Light source, direction and quality. Optional.", "soft lamp light from the left, deep shadows on the far wall"),
            "style": s("The medium, named by what is visible. Optional.", "a 35mm colour photograph with natural grain"),
            "palette": s("Dominant colours, if they matter.", "deep teal and warm amber"),
            "texts": s("Text that must appear in the picture, one per line: TEXT | where | how it is set | what it is.",
                       "Optional. Text in the picture, one per line:\nOPEN LATE | across the top | bold condensed capitals | headline", True),
            "extra": s("Anything else, as full sentences.", "Anything else, as full sentences.", True),
            "no_text": ("BOOLEAN", {"default": True, "tooltip": "Adds the sentence that keeps lettering out of the image. Ignored when texts are given."}),
        }, "optional": _style_inputs()}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("prompt", "check")
    FUNCTION = "build"
    CATEGORY = CAT_PROMPT
    DESCRIPTION = ("Writes a text-to-image caption for H3-Image in the order of the official guide: what the image is, its subjects, "
                   "the layout, then the style, with exact text in double quotes. Use it with the prompt enhancer off.")

    def build(self, subject, setting, composition, lighting, style, palette, texts, extra, no_text, style_preset=S.NONE, style_notes=""):
        if not str(subject).strip():
            raise ValueError("BS H3 Image Caption: 'subject' is empty. Say who or what the image shows.")
        style = ", ".join(x for x in (S.look(style_preset, style_notes), str(style or "").strip().rstrip(".")) if x)
        prompt = G.build_caption(subject, setting, composition, lighting, style, palette, texts, extra, no_text=bool(no_text) and not str(texts).strip())
        return (prompt, _check(prompt, 0))


class BSH3ImageEditBrief:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "refs": (REFS,),
            "overview": ("STRING", {"default": "", "multiline": True, "display_name": "the target image...",
                                    "placeholder": "It completes 'The target image ...':\nshows <Subject 1> wearing <Subject 2>",
                                    "tooltip": "Completes 'The target image ...': 'shows <Subject 1> wearing <Subject 2>'. Use the Subject labels from the label map."}),
            "details": ("STRING", {"default": "", "multiline": True, "display_name": "what changes",
                                   "placeholder": "Optional. Only what is new or changed, as full sentences:\nThe coat is worn open and falls to mid-calf.",
                                   "tooltip": "Only what is new or changed, as full sentences. Literal text goes in single quotes."}),
            "extra_definitions": ("STRING", {"default": "", "multiline": True, "tooltip": "Optional extra 'The ... in <Picture N> is <Subject M>.' sentences."}),
            "extra_relations": ("STRING", {"default": "", "multiline": True, "tooltip": "Optional extra relationship sentences."}),
        }, "optional": _style_inputs()}

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("prompt", "check", "label_map")
    FUNCTION = "build"
    CATEGORY = CAT_PROMPT
    DESCRIPTION = ("Writes the three-part edit paragraph of H3-Image from the reference chain: what each picture is, what the target "
                   "image shows and how each Subject reaches it, then the changed details. Use it with the prompt enhancer off.")

    def build(self, refs, overview, details, extra_definitions, extra_relations, style_preset=S.NONE, style_notes=""):
        numbered = refs_of(refs)
        if not numbered:
            raise ValueError("BS H3 Image Edit Brief: there are no references. Connect H3 Image MultiReference first.")
        if not str(overview).strip():
            raise ValueError("BS H3 Image Edit Brief: 'overview' is empty. Say what the target image shows, e.g. 'shows <Subject 1> in a greenhouse'.")
        prompt = S.add(G.build_edit_brief(numbered, overview, details, extra_definitions, extra_relations), style_preset, style_notes)
        return (prompt, _check(prompt, G.picture_count(numbered)), G.label_map_text(numbered))


class BSH3ImageTaskPrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "task": (list(T.PRESET_NAMES), {"default": T.PRESET_NAMES[0]}),
            "form": (["brief", "instruction"], {"default": "brief",
                                                "tooltip": "brief: the finished prompt for the model, enhancer off. instruction: one short sentence, for the prompt enhancer or an adapter trained on short instructions."}),
            "subject": ("STRING", {"default": "", "multiline": False, "tooltip": "Who or what the task acts on. Empty = the preset's own example."}),
            "target": ("STRING", {"default": "", "multiline": False, "tooltip": "What it becomes, what is added, the new place or look."}),
            "detail": ("STRING", {"default": "", "multiline": True, "tooltip": "Placement, action, how it is worn. Storyboard: one panel per line."}),
            "style": ("STRING", {"default": "", "multiline": False}),
            "texts": ("STRING", {"default": "", "multiline": True, "tooltip": "Text that must appear, one per line: TEXT | where | how it is set | what it is."}),
            "aspect": ([""] + ASPECT_CHOICES, {"default": ""}),
        }, "optional": _style_inputs()}

    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("prompt", "wiring", "check", "brief", "instruction")
    FUNCTION = "build"
    CATEGORY = CAT_PROMPT
    DESCRIPTION = ("A ready prompt for a still-image task (replace, add, remove, relight, restyle, outfit, character sheet, storyboard, "
                   "first and last frame for video and more), in the form you choose, with the wiring: which picture goes into which slot, the size and the settings.")

    def build(self, task, form, subject, target, detail, style, texts, aspect, style_preset=S.NONE, style_notes=""):
        r = S.styled_task(task, T.ImageTaskContext(subject, target, detail, style, texts, aspect), style_preset, style_notes)
        prompt = r.instruction if form == "instruction" else r.brief
        return (prompt, r.wiring_text(), _check(prompt, len(r.pictures), r.family), r.brief, r.instruction)


class BSH3ImagePromptLint:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "pictures": ("INT", {"default": -1, "min": -1, "max": 100, "tooltip": "How many pictures are wired. -1 = unknown: labels are checked for gaps only."}),
            "family": (list(ENCODE_FAMILIES), {"default": "h3-image"}),
            "width": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 32}),
            "height": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 32}),
            "prompt": ("STRING", {"default": "", "multiline": True, "placeholder": "The prompt to check. Type it here or connect a text.",
                                  "tooltip": "Type the prompt here or connect a text. It comes out unchanged."}),
        }}

    RETURN_TYPES = ("STRING", "BOOLEAN", "STRING")
    RETURN_NAMES = ("check", "ok", "prompt")
    FUNCTION = "lint"
    CATEGORY = CAT_PROMPT
    DESCRIPTION = ("Checks an H3-Image prompt before you spend GPU time: picture labels that point at nothing, an enhancer's raw JSON "
                   "sent as the prompt, a p-h3-image request whose ratio does not match the canvas, and how long the prompt is.")

    def lint(self, prompt, pictures, family, width, height):
        r = G.lint_image_prompt(prompt, pictures=None if pictures < 0 else pictures, family=family, canvas=(width, height) if width and height else None)
        return (r.text(), r.ok, prompt)


class BSH3ImageLLMBrief:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mode": (list(G.LLM_MODES), {"default": G.LLM_MODES[0]}),
            "request": ("STRING", {"default": "", "multiline": True, "placeholder": "What you want, in your own words and in any language.",
                                   "tooltip": "What you want, in your own words and in any language."}),
            "aspect": ([""] + ASPECT_CHOICES, {"default": "", "tooltip": "Fix the ratio; empty lets the model choose."}),
            "draft": ("STRING", {"default": "", "multiline": True, "placeholder": "Optional: a prompt to improve.",
                                 "tooltip": "Optional: a prompt to improve instead of starting from the request alone."}),
        }, "optional": {"label_map": ("STRING", {"forceInput": True, "tooltip": "From H3 Image MultiReference: tells the model which pictures and Subjects exist."}),
                        **_style_inputs()}}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("system_prompt", "user_message")
    FUNCTION = "brief"
    CATEGORY = CAT_PROMPT
    DESCRIPTION = ("The system prompt and the message for any chat model (ComfyUI's Generate Text, BS Prompter, an API node) so that it "
                   "writes an H3-Image caption, edit brief or short instruction in the right grammar. Read the answer with BS H3 Image Parse Enhanced.")

    def brief(self, mode, request, aspect, draft, label_map="", style_preset=S.NONE, style_notes=""):
        if not str(request).strip() and not str(draft).strip():
            raise ValueError("BS H3 Image LLM Brief: write a request or give a draft to improve.")
        words = S.look(style_preset, style_notes)
        if words:   # the model writes the style in its own place; this says which one, in full
            request = ("%s\n\nThe picture must look like %s." % (str(request).rstrip(), words)).strip()
        return tuple(G.llm_brief(mode, request, label_map or "", aspect, draft))


class BSH3ImageParseEnhanced:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "text": ("STRING", {"forceInput": True, "tooltip": "The raw answer of a prompt enhancer or chat model."}),
            "megapixels": ("FLOAT", {"default": 16.0, "min": 0.25, "max": 40.0, "step": 0.5, "tooltip": "Used with the enhancer's aspect ratio to give a canvas."}),
            "fallback_aspect": (ASPECT_CHOICES, {"default": "1:1", "tooltip": "Used when the answer carries no ratio."}),
        }}

    RETURN_TYPES = ("STRING", "STRING", "INT", "INT", "STRING")
    RETURN_NAMES = ("prompt", "aspect", "width", "height", "info")
    FUNCTION = "parse"
    CATEGORY = CAT_PROMPT
    DESCRIPTION = ("Reads a prompt enhancer's answer: drops the thinking and code fences, takes the caption out of its JSON and turns "
                   "the aspect ratio into a width and height on the 32 px grid. Sending the raw JSON as the prompt is a common silent failure.")

    def parse(self, text, megapixels, fallback_aspect):
        e = G.parse_enhanced(text)
        if not e.caption:
            raise ValueError("BS H3 Image Parse Enhanced: the answer has no caption in it.\n" + "\n".join(e.notes or []))
        aspect = e.aspect or fallback_aspect
        try:
            w, h = IG.size_for(aspect, megapixels)
        except Exception:
            aspect = fallback_aspect
            w, h = IG.size_for(aspect, megapixels)
        notes = list(e.notes or []) + ["caption: %d characters" % len(e.caption), "canvas: %dx%d (%s at %g MP)" % (w, h, aspect, megapixels)]
        return (e.caption, aspect, w, h, "\n".join(notes))


# ───────────────────────────────────────────────────────────── tools
class BSH3ImageSplitGrid:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE", {"tooltip": "A sheet: a storyboard, a character sheet, a grid of variations."}),
            "rows": ("INT", {"default": 2, "min": 1, "max": 12}),
            "columns": ("INT", {"default": 2, "min": 1, "max": 12}),
            "trim": ("FLOAT", {"default": 0.01, "min": 0.0, "max": 0.2, "step": 0.005,
                               "tooltip": "Fraction of each cell removed on every side, to drop the gutters between panels."}),
        }}

    RETURN_TYPES = ("IMAGE", "INT", "INT", "INT")
    RETURN_NAMES = ("panels", "count", "width", "height")
    FUNCTION = "split"
    CATEGORY = CAT_TOOLS
    DESCRIPTION = ("Cuts a sheet into its panels, left to right and top to bottom, as one batch. Turns a storyboard grid from H3-Image "
                   "into keyframes for MiniMax H3 video (first and last frame, or guides).")

    def split(self, image, rows, columns, trim):
        M = _media()
        panels = M.split_grid(image, rows, columns, trim)
        w, h = M.image_size(panels)
        return (panels, int(panels.shape[0]), w, h)


class BSH3ImageCropRegion:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "x": ("INT", {"default": 0, "min": 0, "max": 16384, "tooltip": "Box to work on, in pixels. Ignored when a mask is connected: the box is then the mask's own."}),
                "y": ("INT", {"default": 0, "min": 0, "max": 16384}),
                "width": ("INT", {"default": 1024, "min": 16, "max": 16384}),
                "height": ("INT", {"default": 1024, "min": 16, "max": 16384}),
                "pad": ("FLOAT", {"default": 1.25, "min": 1.0, "max": 4.0, "step": 0.05, "tooltip": "How much surrounding picture comes along, as a factor of the box. Context makes the edit blend."}),
                "aspect": (["free"] + ASPECT_CHOICES, {"default": "free"}),
                "megapixels": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 40.0, "step": 0.5,
                                         "tooltip": "The size the crop is worked at. 0 = its own pixels. Larger than the crop gives the model more room for detail."}),
            },
            "optional": {"mask": ("MASK", {"tooltip": "Marks the area: the region is drawn around it, and the cropped mask comes out too."})},
        }

    RETURN_TYPES = ("IMAGE", "MASK", REGION, "INT", "INT", "STRING")
    RETURN_NAMES = ("crop", "crop_mask", "region", "width", "height", "info")
    FUNCTION = "crop"
    CATEGORY = CAT_TOOLS
    DESCRIPTION = ("Cuts the area you want to work on out of a large picture, with context around it, and scales it to a working size "
                   "on the 32 px grid. Edit the crop with H3-Image and put it back with BS H3 Image Paste Back: the rest of the picture stays pixel-exact.")

    def crop(self, image, x, y, width, height, pad, aspect, megapixels, mask=None):
        M = _media()
        size = M.image_size(image)
        box = (x, y, width, height)
        if mask is not None:
            box = M.mask_bbox(mask)
            if box is None:
                raise ValueError("BS H3 Image Crop Region: the mask is empty, so there is no area to crop. Paint the area or disconnect the mask.")
        region = IG.region_for(box, size, pad, None if aspect == "free" else aspect, megapixel_target=megapixels)
        crop = M.crop_region(image, region)
        w, h = M.image_size(crop)
        if mask is not None:
            crop_mask = M.crop_mask(mask, region)
        else:
            import torch
            crop_mask = torch.ones((crop.shape[0], h, w), dtype=crop.dtype)
        return (crop, crop_mask, region, w, h, region.text())


class BSH3ImagePasteBack:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The original picture the crop was cut from."}),
                "crop": ("IMAGE", {"tooltip": "The edited crop, at any size: it is scaled back to the region."}),
                "region": (REGION,),
                "feather": ("INT", {"default": 32, "min": 0, "max": 512, "tooltip": "Width in pixels of the blend at the region's edges. Edges that touch the picture's border are not feathered."}),
            },
            "optional": {"mask": ("MASK", {"tooltip": "Optional: only the masked part of the crop is pasted. Either the picture's mask (the soft mask of BS H3 Image Inpaint Mask) or the crop's own mask at its working size (the crop_mask of BS H3 Image Crop Region)."})},
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("image",)
    FUNCTION = "paste"
    CATEGORY = CAT_TOOLS
    DESCRIPTION = ("Puts an edited crop back where BS H3 Image Crop Region took it from, with a feathered edge. Everything outside the "
                   "region is the original, untouched: the answer to edits that drift when the whole frame is redrawn.")

    def paste(self, image, crop, region, feather, mask=None):
        return (_media().paste_region(image, crop, region, feather, mask),)


class BSH3ImageRegisterCrop:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "crop": ("IMAGE", {"tooltip": "The edited crop."}),
                "reference": ("IMAGE", {"tooltip": "The same crop before the edit: the crop output of BS H3 Image Crop Region."}),
                "max_change": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 0.25, "step": 0.005,
                                         "tooltip": "Largest change of size or position accepted, as a fraction of the crop. Beyond it the two are taken as different pictures and the crop passes as it came. 0 switches the node off."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("crop", "info")
    FUNCTION = "register"
    CATEGORY = CAT_TOOLS
    DESCRIPTION = ("Lays an edited crop back over the crop it was made from. An edit often comes back slightly larger or smaller and a few "
                   "pixels off, and then every line that crosses the edge of the zone breaks or doubles when it is pasted. This finds that "
                   "change of size and position and undoes it, so BS H3 Image Paste Back blends two pictures that line up. Put it between the "
                   "edit and the paste.")

    def register(self, crop, reference, max_change):
        if float(max_change) <= 0.0:
            return (crop, "switched off: the crop passes as it came")
        out, i = _media().register_crop(crop, reference, max_change)
        text = "the edit came back at %.2f%% x %.2f%% of the reference's size, shifted (%+.1f, %+.1f) px" % (
            100.0 * i["scale_x"], 100.0 * i["scale_y"], i["shift_x"], i["shift_y"])
        if i["applied"]:
            return (out, text + "; corrected: the difference between the two is %.1f times smaller and they agree on %d%% of the crop" % (i["gain"], round(100.0 * i["agree"])))
        return (out, text + " | not corrected (%s): the crop passes as it came" % i["why"])


class BSH3ImageInpaintMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "mask": ("MASK",),
            "grow": ("INT", {"default": 16, "min": 0, "max": 512, "tooltip": "Pixels added around the painted area."}),
            "feather": ("INT", {"default": 16, "min": 0, "max": 512, "tooltip": "Softness of the compositing mask."}),
            "snap": ("INT", {"default": 16, "min": 1, "max": 64, "tooltip": "Latent cell size. H3-Image's is 16 px: leave it."}),
        }}

    RETURN_TYPES = ("MASK", "MASK", "STRING")
    RETURN_NAMES = ("latent_mask", "soft_mask", "info")
    FUNCTION = "make"
    CATEGORY = CAT_TOOLS
    DESCRIPTION = ("Prepares a painted mask for inpainting with H3-Image: grown and snapped outwards to the 16 px latent grid for Set "
                   "Latent Noise Mask, plus a soft version to composite the result back over the original.")

    def make(self, mask, grow, feather, snap):
        M = _media()
        hard, soft = M.inpaint_mask(mask, grow, feather, snap)
        box = M.mask_bbox(hard)
        info = "empty mask: nothing will be repainted" if box is None else "repaint area %dx%d at (%d, %d), on the %d px grid" % (box[2], box[3], box[0], box[1], snap)
        return (hard, soft, info)


NODE_CLASS_MAPPINGS = {
    "BSH3ImagePlan": BSH3ImagePlan,
    "BSH3ImagePrepare": BSH3ImagePrepare,
    "BSH3ImageReference": BSH3ImageReference,
    "BSH3ImageLabelMap": BSH3ImageLabelMap,
    "BSH3ImageEncode": BSH3ImageEncode,
    "BSH3ImageCaption": BSH3ImageCaption,
    "BSH3ImageEditBrief": BSH3ImageEditBrief,
    "BSH3ImageTaskPrompt": BSH3ImageTaskPrompt,
    "BSH3ImagePromptLint": BSH3ImagePromptLint,
    "BSH3ImageLLMBrief": BSH3ImageLLMBrief,
    "BSH3ImageParseEnhanced": BSH3ImageParseEnhanced,
    "BSH3ImageSplitGrid": BSH3ImageSplitGrid,
    "BSH3ImageCropRegion": BSH3ImageCropRegion,
    "BSH3ImageRegisterCrop": BSH3ImageRegisterCrop,
    "BSH3ImagePasteBack": BSH3ImagePasteBack,
    "BSH3ImageInpaintMask": BSH3ImageInpaintMask,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "BSH3ImagePlan": "BS H3 Image Plan",
    "BSH3ImagePrepare": "BS H3 Image Prepare",
    "BSH3ImageReference": "BS H3 Image Reference",
    "BSH3ImageLabelMap": "BS H3 Image Label Map",
    "BSH3ImageEncode": "BS H3 Image Encode",
    "BSH3ImageCaption": "BS H3 Image Caption",
    "BSH3ImageEditBrief": "BS H3 Image Edit Brief",
    "BSH3ImageTaskPrompt": "BS H3 Image Task Prompt",
    "BSH3ImagePromptLint": "BS H3 Image Prompt Lint",
    "BSH3ImageLLMBrief": "BS H3 Image LLM Brief",
    "BSH3ImageParseEnhanced": "BS H3 Image Parse Enhanced",
    "BSH3ImageSplitGrid": "BS H3 Image Split Grid",
    "BSH3ImageCropRegion": "BS H3 Image Crop Region",
    "BSH3ImageRegisterCrop": "BS H3 Image Register Crop",
    "BSH3ImagePasteBack": "BS H3 Image Paste Back",
    "BSH3ImageInpaintMask": "BS H3 Image Inpaint Mask",
}
