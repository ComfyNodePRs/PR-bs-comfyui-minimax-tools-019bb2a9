# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Prompt grammar for MiniMax H3-Image (and its relatives p-h3-image and the H3 video model as a still).

What the image model is fed in the official ComfyUI workflows, and so what these helpers write:

  caption            Text to image. One fluent English paragraph: what is in the picture, where, how it
                     is lit and in which medium. Any text that must appear is given exactly, in double
                     quotes, with its place on the picture.
  edit brief         Editing with pictures. One paragraph in three parts:
                       1. "The <thing> in <Picture N> is <Subject K>." for every source element used;
                       2. "The target image ..." plus one relationship per Subject (fully preserved,
                          partially preserved, attribute transfer, weak reference);
                       3. only what changes or is new, described concretely.
                     Literal text goes in single quotes.
  edit instruction   One short imperative sentence that names the pictures ("Replace the taxi in
                     <Picture 1> with ..."). What the prompt enhancer receives, and what adapters such
                     as the character-swap LoRA were trained on (they are used without the enhancer).
  p-h3 request       "Aspect ratio: 4:3" and "Request: ..." on two lines, for p-h3-image's upsampler.

Picture numbering follows ComfyUI core: image_1 is <Picture 1> and is the picture being edited.

Pure Python: no torch, no ComfyUI imports.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from . import h3i_grid as IG
from .h3_grammar import LintResult, _one_line

RELATIONS = ("fully preserved", "partially preserved", "attribute transfer", "weak reference")

# role -> (how the Subject is defined, default relation, default kept, default change, transferred property)
_ROLES = {
    "edit base":   ("{what} in <Picture {n}>", "partially preserved", "", "", ""),
    "character":   ("{what} in <Picture {n}>", "partially preserved", "identity, face, hair and clothing",
                    "its pose, placement and lighting follow the target image", ""),
    "object":      ("{what} in <Picture {n}>", "partially preserved", "shape, colours, materials and markings",
                    "its placement, scale and lighting follow the target image", ""),
    "garment":     ("{what} in <Picture {n}>", "partially preserved", "cut, colour, fabric, pattern and trims",
                    "it is worn on the body in the target image, draping and folding with the pose", ""),
    "environment": ("{what} in <Picture {n}>", "partially preserved", "architecture, surfaces and light",
                    "its framing adapts to the target image", ""),
    "text / logo": ("{what} in <Picture {n}>", "partially preserved", "wording, letterforms and colours",
                    "its placement and scale follow the target image", ""),
    "style":       ("The visual style of <Picture {n}>", "weak reference", "", "", "style"),
    "palette":     ("The colour palette of <Picture {n}>", "weak reference", "", "", "colour palette"),
    "lighting":    ("The lighting setup of <Picture {n}>", "attribute transfer", "", "", "lighting"),
    "pose":        ("The pose of {what_lc} in <Picture {n}>", "attribute transfer", "", "", "pose"),
    "layout":      ("The layout and composition of <Picture {n}>", "attribute transfer", "", "", "layout"),
    "material":    ("The material and finish of {what_lc} in <Picture {n}>", "attribute transfer", "", "", "material and finish"),
}
ROLES = tuple(_ROLES)
_DEFAULT_WHAT = {
    "edit base": "Everything", "character": "The person", "object": "The object", "garment": "The garment",
    "environment": "The setting", "text / logo": "The logo", "pose": "the person", "material": "the object",
}


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def _lc(text: str) -> str:
    return text[:1].lower() + text[1:] if text and not text[:2].isupper() else text


def _article(text: str) -> str:
    """'woman in a red coat' -> 'The woman in a red coat'; text that already starts with a determiner is kept."""
    text = _one_line(text).rstrip(".")
    if not text:
        return ""
    first = text.split()[0].lower()
    if first in ("the", "a", "an", "everything", "all", "every", "each", "both", "this", "that", "these", "those", "his", "her", "their", "its"):
        return _cap(text)
    return "The " + text


def _sentence(text: str) -> str:
    text = _one_line(text)
    if not text:
        return ""
    return text if text[-1] in ".!?" or text.endswith(".'") or text.endswith('."') else text + "."


# ───────────────────────────────────────────────────────────── references
@dataclass
class ImageRef:
    role: str = "edit base"
    description: str = ""       # 'the woman in a red coat'
    relation: str = "auto"
    keeps: str = ""             # partially preserved: what stays
    changes: str = ""           # partially preserved: what changes; weak reference: what may vary
    applies_to: str = ""        # attribute transfer / weak reference: the carrier in the target
    new_picture: bool = True    # False: one more Subject taken from the previous picture
    subject: bool = True        # False: the picture is wired and labelled but defines no Subject
    picture: int = 0            # filled by assign()
    subject_index: int = 0      # filled by assign()
    opens_picture: bool = True  # filled by assign(): this entry carries the picture itself

    def resolved_relation(self) -> str:
        return _ROLES[self.role][1] if self.relation == "auto" else self.relation


def assign(refs):
    """Number pictures and subjects in declaration order. Returns the same list, with labels filled in."""
    picture = subject = 0
    for ref in refs:
        if ref.role not in _ROLES:
            raise ValueError("unknown role %r, use one of: %s" % (ref.role, ", ".join(ROLES)))
        if ref.relation != "auto" and ref.relation not in RELATIONS:
            raise ValueError("unknown relation %r, use auto or one of: %s" % (ref.relation, ", ".join(RELATIONS)))
        ref.opens_picture = bool(ref.new_picture or picture == 0)
        if ref.opens_picture:
            picture += 1
        ref.picture = picture
        if ref.subject:
            subject += 1
            ref.subject_index = subject
        else:
            ref.subject_index = 0
    return refs


def picture_count(refs) -> int:
    return max([r.picture for r in assign(list(refs))] or [0])


def definition(ref: ImageRef) -> str:
    """Part 1 sentence for one reference."""
    template = _ROLES[ref.role][0]
    what = _article(ref.description) or _DEFAULT_WHAT.get(ref.role, "The element")
    text = template.format(what=what, what_lc=_lc(what), n=ref.picture)
    return "%s is <Subject %d>." % (text, ref.subject_index)


def relationship(ref: ImageRef) -> str:
    """Part 2 clause for one reference."""
    tag = "<Subject %d>" % ref.subject_index
    relation = ref.resolved_relation()
    _, _, kept_default, change_default, prop = _ROLES[ref.role]
    if relation == "fully preserved":
        return tag + " is fully preserved."
    if relation == "partially preserved":
        keeps = _one_line(ref.keeps).rstrip(".") or kept_default
        changes = _one_line(ref.changes).rstrip(".") or change_default
        if keeps and changes:
            return "%s is partially preserved; its %s remain, while %s." % (tag, keeps, changes)
        if changes:
            return "%s is partially preserved; %s." % (tag, changes)
        if keeps:
            return "%s is partially preserved; its %s remain." % (tag, keeps)
        return tag + " is partially preserved; everything in it stays as it is except what the change asks for."
    carrier = _one_line(ref.applies_to).rstrip(".") or "the target image"
    prop = prop or _one_line(ref.keeps).rstrip(".") or "appearance"
    if relation == "attribute transfer":
        tail = _one_line(ref.changes).rstrip(".")
        return "%s supplies the exact %s transferred to %s%s." % (tag, prop, carrier, ("; " + tail) if tail else "")
    vary = _one_line(ref.changes).rstrip(".") or "the new design is free to vary in its details"
    return "%s serves as a weak %s reference for %s; %s." % (tag, prop, carrier, vary)


def label_map_text(refs) -> str:
    refs = assign(list(refs))
    if not refs:
        return "No pictures declared: this is text to image."
    lines = []
    for ref in refs:
        slot = "image_%d" % ref.picture if ref.opens_picture else "(same picture)"
        line = "%-15s <Picture %d>" % (slot, ref.picture)
        if ref.subject:
            line += "  <Subject %d>" % ref.subject_index
        line += "  %s, %s" % (ref.role, ref.resolved_relation() if ref.subject else "no subject")
        if ref.description:
            line += ": " + _one_line(ref.description)
        lines.append(line)
    lines.append("<Picture 1> is the picture being edited.")
    return "\n".join(lines)


# ───────────────────────────────────────────────────────────── builders
def text_element(text: str, where: str = "", style: str = "", what: str = "text", quote: str = '"') -> str:
    """'The headline reads "OPEN LATE" in bold condensed capitals across the top edge.'"""
    text = str(text).strip()
    if not text:
        return ""
    out = "The %s reads %s%s%s" % (_one_line(what) or "text", quote, text, quote)
    if _one_line(style):
        out += " in " + _one_line(style).rstrip(".")
    if _one_line(where):
        out += " " + _one_line(where).rstrip(".")
    return out + "."


def parse_text_lines(block: str, quote: str = '"'):
    """Lines of 'TEXT | where | style | what' -> sentences. Empty lines are skipped."""
    out = []
    for raw in (block or "").splitlines():
        if not raw.strip():
            continue
        parts = [p.strip() for p in raw.split("|")]
        parts += [""] * (4 - len(parts))
        sentence = text_element(parts[0], parts[1], parts[2], parts[3] or "text", quote)
        if sentence:
            out.append(sentence)
    return out


_PREPOSITIONS = ("in", "on", "at", "inside", "outside", "under", "by", "near", "against", "among", "beside", "within",
                 "over", "above", "below", "behind", "before", "between", "across", "along", "amid", "atop", "beneath")


NO_TEXT_SENTENCE = "The image contains no text, letters or numbers."     # the wording of the official prompt guide


def build_caption(subject: str, setting: str = "", composition: str = "", lighting: str = "", style: str = "",
                  palette: str = "", texts: str = "", extra: str = "", no_text: bool = False, kind: str = "") -> str:
    """A text-to-image caption: one paragraph in the order of the official guide. What the image is and
    what it is for (`kind`), the subjects and what they do, the layout, then style through visible
    colour, material and light. Exact text goes in double quotes with its place."""
    subject, setting = _one_line(subject).rstrip("."), _one_line(setting).rstrip(".")
    if subject and setting and setting.split()[0].lower() in _PREPOSITIONS:
        subject, setting = "%s %s" % (subject, _lc(setting)), ""
    parts = [_sentence(_cap(kind)), _sentence(_cap(subject)), _sentence(_cap(setting)), _sentence(_cap(composition)), _sentence(_cap(lighting))]
    parts += parse_text_lines(texts, '"')
    parts += [_sentence(_cap(palette)), _sentence(_cap(style)), _sentence(_cap(extra))]
    if no_text and not (texts or "").strip():
        parts.append(NO_TEXT_SENTENCE)
    return " ".join(p for p in parts if p)


def build_edit_brief(refs, overview: str, details: str = "", extra_definitions: str = "", extra_relations: str = "") -> str:
    """The three-part edit paragraph. `overview` completes 'The target image ...'."""
    refs = [r for r in assign(list(refs))]
    subjects = [r for r in refs if r.subject]
    part1 = [definition(r) for r in subjects]
    if _one_line(extra_definitions):
        part1.append(_sentence(_one_line(extra_definitions)))
    overview = _one_line(overview).rstrip(".")
    if overview.lower().startswith("the target image"):
        head = _cap(overview) + "."
    else:
        head = "The target image %s." % (_lc(overview) if overview else "shows the result of the edit")
    part2 = [head] + [relationship(r) for r in subjects]
    if _one_line(extra_relations):
        part2.append(_sentence(_one_line(extra_relations)))
    part3 = [_sentence(_one_line(details))] if _one_line(details) else []
    return " ".join(part1 + part2 + part3)


INSTRUCTION_VERBS = {
    # {detail} joins the sentence after a comma (a placement, a manner); {sentence} follows it as a sentence of its own
    "replace":     "Replace {subject} in <Picture 1> with {target}{detail}.",
    "add":         "Add {target} to <Picture 1>{detail}.",
    "remove":      "Remove {subject} from <Picture 1> and rebuild what was behind it{detail}.",
    "change":      "Change {subject} in <Picture 1> to {target}{detail}.",
    "background":  "Replace the background of <Picture 1> with {target}, keeping {subject} unchanged.{sentence}",
    "relight":     "Relight <Picture 1> as {target}, keeping every object, pose and framing.{sentence}",
    "restyle":     "Redraw <Picture 1> in {target}, keeping its composition and every element in place.{sentence}",
    "swap person": "Swap only {subject} in <Picture 1> with the character from <Picture 2>. Keep the original scene, framing, other people, and the target's placement and action.{sentence}",
    "dress":       "Dress {subject} in <Picture 1> in the garment from <Picture 2>{detail}, keeping the face, pose and background.",
    "place":       "Place the object from <Picture 2> in <Picture 1>{detail}, matching the scene's light, scale and perspective.",
    "extend":      "Extend <Picture 1> beyond its frame to {target}, continuing the scene naturally.{sentence}",
    "text":        "Change the wording of {subject} in <Picture 1> to {target}, keeping its font, colour and placement.{sentence}",
}


def short_instruction(verb: str, subject: str = "", target: str = "", detail: str = "") -> str:
    """One imperative sentence for the enhancer or for an adapter trained on short instructions."""
    if verb not in INSTRUCTION_VERBS:
        raise ValueError("unknown instruction %r, use one of: %s" % (verb, ", ".join(INSTRUCTION_VERBS)))
    subject = _lc(_article(subject)) if _one_line(subject) else "the main subject"
    target = _one_line(target).rstrip(".") or "the new content"
    detail = _one_line(detail).rstrip(".")
    text = INSTRUCTION_VERBS[verb].format(subject=subject, target=target, detail=(", " + detail) if detail else "",
                                          sentence=(" " + _cap(detail) + ".") if detail else "")
    return text.replace(" ,", ",").replace(",.", ".").replace("..", ".")


def ph3_edit(change: str, keep: str = "") -> str:
    """p-h3-image's one-line edit form: the change written as the finished result, then what must stay."""
    change = _one_line(change).rstrip(".")
    keep = _one_line(keep).rstrip(".") or "everything else"
    return "Edit <Picture 1>. %s. Keep %s exactly as it is." % (_cap(change), keep)


def ph3_request(aspect: str, request: str) -> str:
    return "Aspect ratio: %s\nRequest: %s" % (str(aspect).strip(), _one_line(request))


_RX_PH3 = re.compile(r"(?is)^\s*Aspect ratio:\s*(?P<aspect>[^\n]+)\n\s*Request:\s*(?P<request>.+)$")


def parse_ph3(prompt: str):
    m = _RX_PH3.match(prompt or "")
    return (m.group("aspect").strip(), m.group("request").strip()) if m else None


# ───────────────────────────────────────────────────────────── enhancer output
_RX_THINK = re.compile(r"(?is)<think>.*?</think>")
_RX_RATIO = re.compile(r"^\s*(\d+)\s*[:/xX]\s*(\d+)\s*$")


def _json_objects(text: str):
    """Every balanced {...} span of a string, outermost first, tolerant of braces inside JSON strings."""
    spans, depth, start, in_string, escape = [], 0, -1, False, False
    for i, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"' and depth:
            in_string = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                spans.append(text[start:i + 1])
    return spans


@dataclass
class Enhanced:
    caption: str
    aspect: str = ""
    found_json: bool = False
    notes: list = field(default_factory=list)


def parse_enhanced(text: str) -> Enhanced:
    """Read a prompt enhancer's answer: the JSON object with `expanded_caption` and `aspect_ratio`
    (text to image) or `target_aspect_ratio` (edit). Thinking blocks and code fences are ignored; when
    no JSON is found the text itself is taken as the caption."""
    raw = _RX_THINK.sub("", text or "").strip()
    raw = re.sub(r"(?s)^```[a-zA-Z]*\s*(.*?)\s*```$", r"\1", raw).strip()
    notes = []
    for span in _json_objects(raw):
        try:
            data = json.loads(span)
        except ValueError:
            continue
        if isinstance(data, dict) and isinstance(data.get("expanded_caption"), str):
            aspect = data.get("aspect_ratio") or data.get("target_aspect_ratio") or ""
            aspect = str(aspect).strip()
            if aspect and not _RX_RATIO.match(aspect):
                notes.append("aspect ratio %r is not W:H; ignored" % aspect)
                aspect = ""
            extra = sorted(set(data) - {"expanded_caption", "aspect_ratio", "target_aspect_ratio"})
            if extra:
                notes.append("extra keys ignored: " + ", ".join(extra))
            return Enhanced(" ".join(data["expanded_caption"].split()), aspect.replace(" ", ""), True, notes)
    notes.append("no JSON object with expanded_caption was found; the text is used as it is")
    return Enhanced(" ".join(raw.split()), "", False, notes)


# ───────────────────────────────────────────────────────────── lint
_RX_LABEL = re.compile(r"<(Picture|Video|Audio|Subject) (\d+)>")
_RX_API = re.compile(r"@Image\s?(\d+)", re.I)
_RX_AT_PICTURE = re.compile(r"@Picture\s?(\d+)")
_RX_DEF = re.compile(r"\bis <Subject (\d+)>")
_RX_REL = re.compile(r"<Subject (\d+)> (?:is fully preserved|is partially preserved|supplies|serves as)")
_RX_FULL = re.compile(r"<Subject (\d+)> is fully preserved\.")


def detect_format(prompt: str) -> str:
    if parse_ph3(prompt):
        return "p-h3 request"
    if "subject_definitions:" in prompt:
        return "six-section brief"
    if "<Subject " in prompt:
        return "edit brief"
    if "<Picture " in prompt:
        return "edit instruction"
    return "caption"


def lint_image_prompt(prompt: str, pictures: int | None = None, family: str = "h3-image", canvas=None) -> LintResult:
    """Check an image prompt against what is wired. Errors are things that break the run or silently
    point at nothing; warnings are departures from the grammar the model was trained on."""
    res = LintResult([], [], [])
    text = prompt or ""
    if not text.strip():
        res.errors.append("the prompt is empty")
        return res
    fmt = detect_format(text)
    res.info.append("format: %s, %d characters, %d words" % (fmt, len(text), len(text.split())))
    stripped = text.lstrip()
    if stripped.startswith("{") and "expanded_caption" in stripped:
        res.errors.append("this is the enhancer's raw JSON: extract expanded_caption first (BS H3 Image Parse Enhanced)")
    labels = _RX_LABEL.findall(text)
    for kind in ("Video", "Audio"):
        if any(k == kind for k, _ in labels):
            res.errors.append("<%s N> labels belong to the video model (Ref2VA); the image models only know <Picture N>" % kind)
    api = _RX_API.findall(text)
    if api:
        res.warnings.append("@Image%s is the syntax of the cloud API node; the local models read <Picture %s>" % (api[0], api[0]))
    at = _RX_AT_PICTURE.findall(text)
    if at:
        res.warnings.append("@Picture %s: the enhancer reads it as <Picture %s>, the model itself was trained on the angle-bracket form" % (at[0], at[0]))
    used = sorted({int(n) for k, n in labels if k == "Picture"})
    if used:
        if pictures is not None and pictures == 0:
            res.errors.append("the prompt names <Picture %d> but no picture is wired" % used[0])
        elif pictures is not None and used[-1] > pictures:
            res.errors.append("the prompt names <Picture %d> but only %d picture(s) are wired" % (used[-1], pictures))
        missing = [n for n in range(1, used[-1] + 1) if n not in used]
        if missing and fmt != "edit instruction":
            res.warnings.append("picture(s) never named: " + ", ".join("<Picture %d>" % n for n in missing))
    if pictures:
        unused = [n for n in range(1, pictures + 1) if n not in used]
        if unused and family != "p-h3-image":
            res.warnings.append("wired but never named in the prompt: " + ", ".join("<Picture %d>" % n for n in unused))
        limit = IG.PH3_MAX_REFERENCES if family == "p-h3-image" else IG.MAX_REFERENCES
        if pictures > limit:
            res.errors.append("%d pictures wired, the node takes at most %d" % (pictures, limit))
    if fmt == "edit brief":
        defined = [int(n) for n in _RX_DEF.findall(text)]
        related = [int(n) for n in _RX_REL.findall(text)]
        subjects = sorted({int(n) for k, n in labels if k == "Subject"})
        for n in subjects:
            if n not in defined:
                res.warnings.append("<Subject %d> is used but never defined ('The ... in <Picture N> is <Subject %d>.')" % (n, n))
            elif n not in related:
                res.warnings.append("<Subject %d> has no relationship clause (fully preserved, partially preserved, supplies ..., serves as ...)" % n)
        for n in sorted(set(related)):
            if related.count(n) > 1:
                res.warnings.append("<Subject %d> has more than one relationship clause; give each Subject exactly one" % n)
        if defined and "The target image" not in text:
            res.warnings.append("no 'The target image ...' sentence: the overview is what separates the definitions from the changes")
        if defined and "The target image" in text:
            first_def = text.find("is <Subject")
            if text.find("The target image") < first_def:
                res.warnings.append("a Subject is defined after 'The target image': finish every definition first")
        for n in sorted({int(x) for x in _RX_FULL.findall(text)}):
            tail = text[text.rfind("<Subject %d> is fully preserved." % n):]
            if re.search(r"<Subject %d> (?:is|has|wears|shows|appears|looks)\b(?! fully preserved)" % n, tail):
                res.warnings.append("<Subject %d> is fully preserved but described again later: use the bare label only as an anchor" % n)
        if "\n" in text.strip():
            res.warnings.append("an edit brief is one continuous paragraph: remove the line breaks")
        if re.search(r'"[^"\n]{1,200}"', text):
            res.info.append("literal text in an edit brief goes in single quotes ('...'); double quotes are for text-to-image captions")
    if fmt == "caption":
        words = len(text.split())
        if family == "h3-image" and words < 40:
            res.info.append("a short caption: H3-Image was trained on long, concrete captions; run it through the prompt enhancer or expand it")
        if re.search(r"[“”]", text):
            res.info.append("curly quotes found: give text that must appear in the picture in straight double quotes")
    if family == "p-h3-image":
        parsed = parse_ph3(text)
        edit_line = text.lstrip().startswith("Edit <Picture")
        if not parsed and "subject_definitions:" not in text and not edit_line:
            res.info.append("p-h3-image expects 'Aspect ratio: W:H' + 'Request: ...' for text to image, or "
                            "'Edit <Picture 1>. <result>. Keep <what stays> exactly as it is.' for an edit")
        if edit_line and ("Keep" not in text or "\n" in text.strip()):
            res.warnings.append("p-h3-image uses a one-line edit as it is only when it contains 'Keep' and no line break")
        if parsed and canvas:
            try:
                aw, ah = IG.parse_aspect(parsed[0])
                if abs((aw / ah) / (canvas[0] / canvas[1]) - 1.0) > 0.03:
                    res.warnings.append("the request says %s but the canvas is %dx%d (%s): keep both equal"
                                        % (parsed[0], canvas[0], canvas[1], IG.closest_aspect(*canvas)))
            except ValueError:
                res.warnings.append("could not read the aspect ratio %r" % parsed[0])
    if len(text) > IG.PROMPT_TOKEN_LIMIT * 3.5:
        res.warnings.append("%d characters is close to or over the %d-token limit of the text encoder: the end may be cut off"
                            % (len(text), IG.PROMPT_TOKEN_LIMIT))
    if pictures and len(text) > IG.API_MAX_PROMPT_CHARS:
        res.warnings.append("%d characters: the cloud API caps a prompt with pictures at %d" % (len(text), IG.API_MAX_PROMPT_CHARS))
    return res


# ───────────────────────────────────────────────────────────── briefs for an LLM
_ASPECT_LIST = ", ".join(IG.ASPECTS)

_SYSTEM_T2I = """You expand a short request for a still image into the detailed caption MiniMax H3-Image expects, and you choose the canvas shape.

Write ONE fluent English paragraph. Describe a finished picture, not an instruction.
- Keep every hard fact of the request: exact wording of any text, names, counts, values, style, medium, left/right/top/bottom order.
- Decide first what kind of picture it is. A scene or photograph: subject, pose, contact points, scale, environment, light, lens and medium, all physically plausible. A designed piece (poster, card, infographic, interface, packaging, diagram): lay it out as real sections in reading order, and say what each one actually contains.
- Everything requested must be visible. Text that appears in the picture is written exactly, inside double quotes, with where it sits and how it is set.
- For people in action: fix the scene and the camera first, then state the body's orientation relative to the camera (front, back, left or right profile, three-quarter) and keep gaze, torso and limbs consistent with one frozen moment. For hands and contact, say which hand touches what.
- Do not add people. Background figures stay small and unimportant.
- Use knowledge only as things one can see: materials, tools, labels, units, architecture. No backstory.
- Content first, style last. Replace mood words and generic adjectives with visible cues.

Canvas: choose exactly one of %s. An explicit size or ratio in the request wins; otherwise follow the requested deliverable (square for icons and avatars, vertical for posters, covers and phone screens, horizontal for slides and banners); otherwise the natural shape of the main subject. Words like cinematic, portrait or wide-angle do not decide it. When unsure choose 1:1 or a mild ratio. Fix the ratio before you add detail and do not change it afterwards.

Answer with exactly one JSON object and nothing else:
{"expanded_caption": "<the paragraph>", "aspect_ratio": "<ratio>"}""" % _ASPECT_LIST

_SYSTEM_EDIT = """You turn a short image-editing instruction into the description MiniMax H3-Image expects for an edit. You are shown the pictures, labelled <Picture 1>, <Picture 2>, ... in order. <Picture 1> is the picture being edited. There is no result picture: describe the intended result from what you see and what is asked.

Write ONE continuous English paragraph, no headings, no line breaks, in three parts:
1. Definitions. For each source element that stays visible in the result or lends it something, one sentence: "The woman in a red coat in <Picture 1> is <Subject 1>." Name the picture, give just enough visible cues to identify it. Define a property (a colour, a pose, a style, a layout) rather than a whole object when only the property is used. Split an element only when a part needs its own verdict. Readable text or data in a source is transcribed exactly, once, here. Brand-new content and removed content get no Subject.
2. One sentence starting "The target image" that states the result, then exactly one relationship sentence per Subject:
   - "<Subject N> is fully preserved." (nothing about it changes; say nothing more)
   - "<Subject N> is partially preserved; its ... remain, while ... ." (name what stays and what changes)
   - "<Subject N> supplies the exact <property> transferred to <carrier>." (only that property)
   - "<Subject N> serves as a weak <quality> reference for <carrier>; ... ." (loose inspiration, say what may vary)
   A Subject cannot be fully preserved if anything inside it changes, including new shadows or relighting.
3. Only what changes or is new: its final appearance, concrete and vivid, with scale, contact, occlusion, shadow, reflection and perspective so it sits in the scene. Never re-describe a fully preserved Subject; use its bare label as an anchor ("beside <Subject 2>"). For a partially preserved Subject describe only the changed parts.

Text that must appear, and any text you are asked to write, is given complete and literal in single quotes; if no wording is supplied, write it yourself. Keep quoted text in its own language. Everything else is English.

Canvas: if the user gives a ratio, use it. Otherwise keep the ratio of the picture being edited unless the edit itself changes the shape (extending, cropping); with nothing to go on use 16:9.

Answer with exactly one JSON object and nothing else:
{"expanded_caption": "<the paragraph>", "target_aspect_ratio": "W:H"}"""

_SYSTEM_INSTRUCTION = """You write one short image-editing instruction for MiniMax H3-Image, to be used WITHOUT a prompt enhancer (for example with an adapter trained on short instructions).

One or two imperative sentences in English. Name every picture you rely on as <Picture 1>, <Picture 2>, ...; <Picture 1> is the picture being edited. Point at the thing to change by what is visible (who, where in the frame, what it wears or looks like). Say what must stay: scene, framing, other people, placement, action. Do not describe the whole picture. Text that must appear goes in double quotes.

Answer with the instruction only."""

LLM_MODES = ("text to image", "edit brief", "edit instruction")


def llm_brief(mode: str, request: str, label_map: str = "", aspect: str = "", draft: str = ""):
    """(system prompt, user message) for any chat model or for ComfyUI's Generate Text node.

    The answers of the first two modes are JSON that BS H3 Image Parse Enhanced (or the stock
    JSON Extract String) reads back.
    """
    if mode not in LLM_MODES:
        raise ValueError("unknown mode %r, use one of: %s" % (mode, ", ".join(LLM_MODES)))
    system = {"text to image": _SYSTEM_T2I, "edit brief": _SYSTEM_EDIT, "edit instruction": _SYSTEM_INSTRUCTION}[mode]
    lines = []
    if mode != "text to image" and _one_line(label_map):
        lines += ["Pictures and what each is for:", label_map.strip(), ""]
    aspect = _one_line(aspect)
    if mode == "text to image":
        if aspect and aspect.lower() not in ("auto", "adaptive"):
            lines.append("The canvas is fixed at %s: answer with that ratio." % aspect)
    elif mode == "edit brief":
        lines.append("Aspect ratio selection: %s" % (aspect if aspect and aspect.lower() != "auto" else "adaptive"))
    lines.append("%s: %s" % ("Request" if mode == "text to image" else "Editing instruction", json.dumps(_one_line(request), ensure_ascii=False)))
    if _one_line(draft):
        lines += ["", "An earlier draft to improve, keep what is right in it:", draft.strip()]
    return system, "\n".join(lines)
