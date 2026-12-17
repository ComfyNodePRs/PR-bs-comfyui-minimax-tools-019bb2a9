# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""The fields each production task asks for, named for what they are in that task.

A task prompt has a handful of blanks, and each task uses them for a different thing: in a character swap the two blanks are
'who is replaced' and 'the new character'; in a restyle there is one, 'the new look'. The task nodes show, for the chosen task, only
its own blanks under those names. This module is that table, for the video tasks (h3_tasks) and the still-image tasks (h3i_tasks),
and the step from the filled blanks to the task's context. Pure Python: no torch, no ComfyUI.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from . import h3_grammar as G
from . import h3_grid as grid
from . import h3_tasks as T
from . import h3i_styles as S
from . import h3i_tasks as IT

EMPTY = " Empty = the example shown in grey."


@dataclass(frozen=True)
class Field:
    label: str            # the name on the node; also the input's id, so it reads the same in a saved workflow
    attr: str             # the blank of the task it fills
    kind: str = "line"    # line | text | toggle | language
    example: str = ""     # what the task writes when the blank is left empty, shown in grey in the box
    help: str = ""
    advanced: bool = False

    @property
    def default(self):
        return {"toggle": True, "language": "English"}.get(self.kind, "")

    @property
    def tooltip(self):
        if self.kind == "toggle":
            return self.help or "Turn it off when that input is not connected: the prompt then leaves its label out."
        if self.kind == "language":
            return self.help or "The language of the spoken line."
        return (self.help + EMPTY).strip() if self.example else self.help


def _line(label, attr, example="", help="", advanced=False):
    return Field(label, attr, "line", example, help, advanced)


def _text(label, attr, example="", help="", advanced=False):
    return Field(label, attr, "text", example, help, advanced)


def _toggle(label, attr, help=""):
    return Field(label, attr, "toggle", "", help)


def _speech(label="spoken line", example="Optional. The words, without quotes.", advanced=False):
    return (Field(label, "dialogue", "text", example, "The words that are said, without quotes or tags.", advanced),
            Field("language", "language", "language", advanced=advanced),
            Field("tone of voice", "voice", "line", "in a low, steady voice", "Optional: how the line is said.", True))


_SOUND_ON = _toggle("the source video has sound", "source_has_audio",
                    "On when the sound of the source video is connected (video_1_sound): the prompt then reuses it as the final track.")

# ───────────────────────────────────────────────────────────── video tasks
VIDEO = {
    "consistent character": (
        _line("who it is", "subject", "the person", "The character of picture_1, in a few words: 'a woman in her forties with short silver hair'."),
        _text("what they do", "target", "stands in a quiet street and looks at the camera", "The action, as it would follow the character's name."),
        *_speech()),
    "character swap": (
        _line("who is replaced", "subject", "the main performer", "The performer of the source video who leaves: 'the man in the grey coat'."),
        _text("the new character", "target", "the new character", "Who takes their place, as seen in picture_1."),
        _SOUND_ON),
    "head / face swap (masked)": (
        _line("whose head is replaced", "subject", "the man in the scene", "The person under the mask."),),
    "background swap (masked)": (
        _line("who stays", "subject", "the person in the scene", "Who or what is kept exactly as shot."),
        _text("the new place", "target", "a night market lit by warm lanterns", "Where the action now happens."),
        _toggle("a picture of the place is connected", "use_image")),
    "motion transfer": (
        _line("who moves", "subject", "the character", "The character of picture_1 who takes the motion of the video."),
        _line("where it happens", "detail", "in the same kind of space", "The place of the new shot: 'on an empty beach at dawn'.")),
    "performance reference": (
        _line("who performs", "subject", "the character", "The character of picture_1 who takes the performance of the video."),
        _line("where it happens", "detail", "in the same kind of space", "The place of the new shot.")),
    "camera transfer": (
        _line("who or what is filmed", "subject", "the subject", "What picture_1 shows."),
        _text("what they do", "target", "stays in place", "The action while the camera repeats the move of the video.")),
    "exact voice (audio reuse)": (
        _line("who speaks", "subject", "the speaker", "The person of picture_1."),
        _line("where and how", "detail", "looking at the camera in a quiet room", "The framing and place while the line is said."),
        *_speech("the exact words of the recording", "The words of the recording, exactly as they are said.")),
    "voice timbre (audio reference)": (
        _line("who speaks", "subject", "the speaker", "The person of picture_1."),
        _line("where and how", "detail", "looking at the camera in a quiet room", "The framing and place while the line is said."),
        *_speech("the new line", "The new words, said with the voice of the recording.")),
    "restyle": (
        _text("the new look", "target", "hand-painted watercolor animation", "The medium or look the whole clip is re-rendered in."),
        _toggle("a style picture is connected", "use_image"),
        _SOUND_ON),
    "previz render (clay video)": (
        _text("the final look", "target", "photorealistic footage at golden hour", "What the grey previz becomes."),
        _text("what happens", "detail", "The action of the structure video plays out in full", "The action, told as a filmed shot."),
        _toggle("a look picture is connected", "use_image")),
    "continuation (reference)": (
        _text("what happens next", "target", "the action goes on naturally", "What follows the last moment of the source video."),
        _SOUND_ON),
    "insert object (masked)": (
        _line("the object", "target", "the object", "What is added, as seen in picture_1: 'a red enamel teapot'."),
        _line("where it goes", "detail", "placed naturally in the marked area", "Its place in the scene: 'on the table to her left'."),
        _toggle("a picture of the object is connected", "use_image")),
    "dub / lipsync (masked)": (
        _line("who speaks", "subject", "The presenter", "Who says the new line, with a capital: 'The presenter'."),
        *_speech("the new line", "The new words, in the same voice.")),
    "modify detail (masked)": (
        _line("who or what changes", "subject", "The man", "With a capital, it opens the sentence: 'The man'."),
        _text("the change", "target", "wears round gold-rimmed glasses that stay fixed on his nose as he moves", "What is now different, as it would follow 'The man now ...'.")),
    "digital makeup (masked)": (
        _line("whose face", "subject", "the woman's face", "As it would follow 'A close shot of ...'."),
        _text("the look of the skin", "target", "Her skin is even and natural with visible pores; the dark circles under her eyes are gone",
              "A full sentence on how the face now looks.")),
    "face refine (crop, mask, reference)": (
        _line("who it is", "subject", "the woman", "The person of the close-up, in a few words."),
        _text("what the head does", "target", "looks ahead and turns her head to one side", "The movement of the head in this shot, as it would follow 'who ...'."),
        _text("skin and hair detail", "detail", "Natural skin texture with fine pores; eyelashes, eyebrows and single strands of hair are sharply defined",
              "The detail the refine brings out."),
        _toggle("an identity picture is connected", "use_image"),
        *_speech(advanced=True)),
    "zone refine (crop, mask)": (
        _line("what the zone shows", "subject", "the front of the tram", "The thing inside the crop."),
        _text("what it does", "target", "comes closer along the street", "Its movement in the shot, as it would follow 'which ...'."),
        _text("the detail to bring out", "detail", "Edges, lettering and surface texture are sharply defined and stay the same from frame to frame"),
        _toggle("a reference picture is connected", "use_image")),
    "remove object (masked)": (
        _text("what is seen in its place", "target", "The wall behind the subject is empty: plain plaster lit by soft daylight",
              "Describe the clean background, never the object that leaves."),),
    "reframe / outpaint (masked)": (
        _text("what the new areas show", "target", "Above the subject the trees continue into a pale sky; below, the path extends toward the camera"),),
    "extend (latent overlap)": (
        _text("what happens next", "target", "The action goes on naturally", "What the longer take adds, as full sentences."),),
    "bridge two clips": (
        _line("the take they belong to", "detail", "shot", "As it would follow 'from the same continuous ...': 'tracking shot along the quay'."),),
    "foley / audio only": (
        _text("the sounds", "target", "Every action in the shot makes its own clear sound at the moment it happens", "What is heard, in the order it happens."),),
}

# ───────────────────────────────────────────────────────────── still-image tasks
_STYLE = _line("style", "style", "A 35mm colour photograph with natural grain and shallow depth of field", "The medium and the look.")
_TEXTS = _text("text in the picture", "texts", "", "Text that must appear, one per line: TEXT | where | how it is set | what it is.")

IMAGE = {
    "text to image": (
        _text("subject", "subject", "A lighthouse keeper pouring tea from a dented kettle", "Who or what, and what they are doing."),
        _line("setting", "target", "inside a round stone room with a spiral stair and a rain-streaked window"),
        _text("framing and light", "detail", "Medium shot from slightly below, soft lamp light from the left, deep shadows on the far wall"),
        _STYLE, Field("text in the picture", "texts", "text", "", _TEXTS.help, True)),
    "poster / typography": (
        _text("what the poster shows", "subject", "A jazz festival poster with a saxophone player in silhouette"),
        _text("layout", "target", "The figure fills the lower two thirds, the title block sits in the top third, a thin footer band runs along the bottom"),
        _TEXTS,
        _line("style", "style", "Flat two-colour screen print, cream paper, deep blue and vermilion inks"),
        _line("extra", "detail", "", "Anything else, as a full sentence.", True)),
    "storyboard grid (keyframes)": (
        _line("the character", "subject", "courier", "The person of picture_1, in a few words."),
        _text("panels, one per line", "detail", "a wide shot of a courier on a bicycle crossing an empty square at dawn", "One line per panel, in reading order."),
        _line("style", "style", "Consistent cinematic photography, the same light and colour grade in every panel")),
    "video first frame": (
        _text("subject", "subject", "A woman in a yellow raincoat standing at a tram stop, looking down the track", "Who or what, in the pose the shot starts from."),
        _line("setting", "target", "on a wet cobbled street at blue hour, shop windows glowing behind her"),
        _text("framing and light", "detail", "Wide shot at eye level, she stands on the left third with open space to the right"),
        _line("style", "style", "A film still, anamorphic lens, soft practical light, no motion blur")),
    "video last frame": (
        _text("what has happened", "target", "The tram has arrived and its doors stand open, the woman has stepped forward with one foot on the step",
              "The end of the shot, a few seconds after picture_1."),
        _line("what moves on", "detail", "their positions and poses move on to the later moment", "As it would follow 'its people and objects remain, while ...'.", True)),
    "replace object": (
        _line("what is replaced", "subject", "vintage yellow taxi"),
        _text("what replaces it", "target", "a pastel pink ice-cream truck with a scalloped awning and a glowing service window"),
        _line("how it sits", "detail", "sitting in the same side profile at the curb")),
    "add object": (
        _text("what is added", "target", "a small brown terrier sitting upright"),
        _line("where", "detail", "on the pavement to the left of the bench, looking at the camera")),
    "remove object": (
        _line("what is removed", "subject", "parked scooter on the right"),
        _line("what continues behind it", "detail", "the wall and the pavement")),
    "background swap": (
        _line("who or what stays", "subject", "woman in the grey suit"),
        _text("the new background", "target", "a sunlit greenhouse full of tall ferns"),
        _text("its details and light", "detail", "glass roof overhead, a gravel path behind her, light coming from the upper left")),
    "relight / time of day": (
        _text("the new light", "target", "a clear night lit by a full moon and two warm street lamps"),
        _text("how it falls", "detail", "cool blue fill from above, warm pools of light on the ground, windows glowing")),
    "restyle": (
        _text("the new style", "target", "a gouache illustration with flat shapes, visible brush texture and a limited warm palette"),
        _line("its traits", "detail", "outlines are soft, shadows are single flat tones")),
    "style from picture": (
        _line("style notes", "detail", "", "Optional: what to take from the style picture, as a full sentence."),),
    "character swap (LoRA)": (
        _line("who is replaced", "subject", "red-haired woman in the dark high-collared jacket in the close foreground"),
        _line("extra instruction", "detail", "", "Optional, a full sentence.")),
    "character in a new scene": (
        _line("who it is", "subject", "man with the grey beard and the green wool coat"),
        _text("what they do and where", "target", "sitting at a cafe terrace at dusk, stirring a small cup of coffee"),
        _text("framing and light", "detail", "Medium shot at table height, string lights out of focus behind him, warm light from a candle on the table")),
    "character in a photographed place": (
        _line("who it is", "subject", "woman with short silver hair in the navy boiler suit"),
        _line("the place", "target", "narrow street in front of the bookshop", "What picture_2 shows."),
        _text("what they do there", "detail", "She sits on the green bench reading a paperback, seen from across the street")),
    "character sheet": (
        _line("who it is", "subject", "woman with short silver hair and the navy boiler suit"),
        _line("light", "detail", "even, soft studio light")),
    "outfit / try-on": (
        _line("who wears it", "subject", "woman standing in the studio"),
        _line("the garment", "target", "long camel wool coat", "What picture_2 shows."),
        _line("how it is worn", "detail", "worn open over what she already wears, falling to mid-calf")),
    "pose transfer": (
        _line("who is posed", "subject", "dancer in the white shirt"),
        _line("whose pose", "target", "figure", "Who shows the pose in picture_2."),
        _text("the pose in words", "detail", "weight on the left leg, right arm raised above the head, chin lifted")),
    "multi-reference composition": (
        _line("the person", "subject", "woman with short silver hair", "What picture_1 shows."),
        _line("the object", "target", "red enamel teapot", "What picture_2 shows."),
        _text("what happens", "detail", "She stands behind the counter holding the teapot with both hands, medium shot, morning light from the window")),
    "product on location": (
        _line("the product", "subject", "amber glass perfume bottle", "What picture_1 shows."),
        _text("where it stands", "target", "standing on a wet black slate slab with moss and small ferns around it"),
        _text("framing and light", "detail", "Low three-quarter view, soft overcast light from above, fine water droplets on the glass")),
    "colour / material transfer": (
        _line("what changes", "subject", "sofa", "The thing in picture_1 that takes the material."),
        _line("what gives the material", "target", "armchair", "The thing in picture_2."),
        _line("what is taken", "detail", "colour, material and finish")),
    "change on-image text": (
        _line("the sign or text", "subject", "shop sign above the door"),
        _line("the new wording", "target", "PANADERIA LUNA", "Exactly as it must read.")),
    "outpaint / reframe": (
        _line("the new frame", "target", "a wide 16:9 frame"),
        _text("what the new areas show", "detail", "the street continues to both sides with more shop fronts, parked bicycles and the same evening light")),
    "digital makeup": (
        _line("whose face", "subject", "woman facing the camera"),
        _text("the makeup", "target", "a matte deep-red lip and a thin black winged eyeliner"),
        _line("its finish", "detail", "the liner ends in a short upward flick, the lip edge is crisp")),
    "detail refine (crop)": (
        _line("the detail", "subject", "metal button", "The thing in the centre of the crop."),
        _line("what changes", "target", "material, colour and finish"),
        _line("extra", "detail", "", "Optional, a full sentence.", True)),
    "restore / clean up": (
        _line("colour and tone", "detail", "natural colour, neutral white balance"),),
    "upscale (re-render)": (
        _text("the detail to resolve", "detail", "natural skin texture, individual hair strands, crisp fabric weave and clean edges"),
        _text("the light and atmosphere", "style", "", "Optional. Say the light the picture has when it is dark or has weather in it: the time of day, "
              "what lights the scene, rain, mist, how deep the shadows are. For example: a rainy night, lit only by one street lamp and an open "
              "doorway, thin mist that catches the light, deep shadows. Left empty, the prompt only asks to keep the light of the picture, and a "
              "dark picture can come back brighter.")),
    "inpaint with a mask": (
        _text("what is added", "target", "a tall brass floor lamp with a cream linen shade"),
        _line("where and how", "detail", "standing on the wooden floor beside the armchair, switched on, casting a warm pool of light")),
}

VIDEO_TASKS = tuple(T.PRESET_NAMES)
IMAGE_TASKS = tuple(IT.PRESET_NAMES)

# ───────────────────────────────────────────────────────────── which reference each field describes
# The node shows it next to the field's name ('who it is · picture_1'), so the user knows which picture the words are about.
# picture_N / video_N / audio_N are the sockets of H3 MultiReference and H3 Image MultiReference; 'source video' is the shot being edited.
_SRC = "source video"
FIELD_REFS = {
    "video": {
        "consistent character": {"who it is": "picture_1"},
        "character swap": {"who is replaced": "video_1", "the new character": "picture_1"},
        "head / face swap (masked)": {"whose head is replaced": _SRC},
        "background swap (masked)": {"who stays": _SRC, "the new place": "picture_1"},
        "motion transfer": {"who moves": "picture_1"},
        "performance reference": {"who performs": "picture_1"},
        "camera transfer": {"who or what is filmed": "picture_1"},
        "exact voice (audio reuse)": {"who speaks": "picture_1", "the exact words of the recording": "audio_1"},
        "voice timbre (audio reference)": {"who speaks": "picture_1"},
        "restyle": {"the new look": "picture_1"},
        "previz render (clay video)": {"the final look": "picture_1"},
        "continuation (reference)": {"what happens next": "after video_1"},
        "insert object (masked)": {"the object": "picture_1"},
        "dub / lipsync (masked)": {"who speaks": _SRC},
        "modify detail (masked)": {"who or what changes": _SRC},
        "digital makeup (masked)": {"whose face": _SRC},
        "face refine (crop, mask, reference)": {"who it is": "picture_1"},
        "zone refine (crop, mask)": {"what the zone shows": "the crop"},
    },
    "image": {
        "video last frame": {"what has happened": "after picture_1"},
        "replace object": {"what is replaced": "picture_1"},
        "remove object": {"what is removed": "picture_1"},
        "background swap": {"who or what stays": "picture_1"},
        "style from picture": {"style notes": "picture_2"},
        "character swap (LoRA)": {"who is replaced": "picture_1"},
        "character in a new scene": {"who it is": "picture_1"},
        "character in a photographed place": {"who it is": "picture_1", "the place": "picture_2"},
        "character sheet": {"who it is": "picture_1"},
        "outfit / try-on": {"who wears it": "picture_1", "the garment": "picture_2"},
        "pose transfer": {"who is posed": "picture_1", "whose pose": "picture_2"},
        "multi-reference composition": {"the person": "picture_1", "the object": "picture_2"},
        "product on location": {"the product": "picture_1"},
        "colour / material transfer": {"what changes": "picture_1", "what gives the material": "picture_2"},
        "change on-image text": {"the sign or text": "picture_1"},
        "digital makeup": {"whose face": "picture_1"},
        "detail refine (crop)": {"the detail": "picture_1"},
    },
}


def fields(table, task):
    if task not in table:
        raise ValueError("unknown task %r. Use one of: %s." % (task, ", ".join(table)))
    return table[task]


def _kind(table):
    return "video" if table is VIDEO else "image"


def field_ref(table, task, field):
    """The reference a field of the task describes ('picture_1', 'video_1', 'source video'...), or ''."""
    return FIELD_REFS[_kind(table)].get(task, {}).get(field.label, "")


def field_display_name(table, task, field):
    ref = field_ref(table, task, field)
    return "%s · %s" % (field.label, ref) if ref else field.label


def field_tooltip(table, task, field):
    ref = field_ref(table, task, field)
    text = field.tooltip or ""
    if not ref:
        return text
    if ref.startswith("after "):
        lead = "What comes after %s." % ref[6:]
    elif ref in ("source video", "the crop"):
        lead = "About %s." % ref
    else:
        lead = "Describes %s (<%s>)." % (ref, ref.replace("_", " ").title())
    return (lead + " " + text).strip()


# ───────────────────────────────────────────────────────────── the references of each task, shown on the node before it runs
_SOCKET = {"ref_image": "picture_%d", "ref_video": "video_%d", "ref_video_audio": "video_%d_sound", "ref_audio": "audio_%d"}


def _video_ref_lines(wiring):
    """[(socket, what goes there)] out of the wiring of a video task: '- character image -> ref_image_0' is picture_1."""
    out = []
    for line in wiring:
        m = re.search(r"^(.*?)\s*->\s*(ref_image|ref_video_audio|ref_video|ref_audio)_(\d+)", line)
        if m:
            out.append((_SOCKET[m.group(2)] % (int(m.group(3)) + 1), m.group(1).strip()))
    return out


def _described_by(table, task, ref):
    names = [f.label for f in fields(table, task) if field_ref(table, task, f) == ref]
    return ("  <- '%s'" % "', '".join(names)) if names else ""


def task_references(table, task):
    """Plain text for the node: how many references the task takes, which socket each goes into and which field describes it."""
    if table is VIDEO:
        result = T.build_task(task, T.TaskContext(seconds=124 / grid.FPS))
        refs = _video_ref_lines(result.wiring)
        if refs:
            lines = ["References: %d, into H3 MultiReference" % len(refs)]
            lines += ["- %s = %s%s" % (sock, what, _described_by(table, task, sock)) for sock, what in refs]
        else:
            lines = ["References: none on H3 MultiReference."]
        src = _described_by(table, task, _SRC)
        if src:
            lines.append("- the source video, masked%s" % src)
        if result.route != "ref":
            lines.append({"masked": "Works on the source video through a mask (NKD Mask Ops -> NKD AV Latent).",
                          "base": "Works on the clips themselves (NKD AV Latent)."}[result.route])
        lines.append("The full wiring is in 'wiring' after it runs.")
        return "\n".join(lines)
    result = IT.build_image_task(task, IT.ImageTaskContext())
    if result.pictures:
        n = len(result.pictures)
        lines = ["References: %d picture%s, into H3 Image MultiReference in this order" % (n, "" if n == 1 else "s")]
        lines += ["- picture_%d = <Picture %d>: %s%s" % (i, i, what, _described_by(table, task, "picture_%d" % i))
                  for i, what in enumerate(result.pictures, start=1)]
    else:
        lines = ["References: none. Text only."]
    canvas = [w for w in result.wiring_text().splitlines() if w.startswith("- canvas:")]
    return "\n".join(lines + canvas)


def task_help(table, task):
    """Markdown for the help popup: the task's references, what each field asks for, and its tips."""
    if table is VIDEO:
        result = T.build_task(task, T.TaskContext(seconds=124 / grid.FPS))
        tips = list(result.tips)
    else:
        result = IT.build_image_task(task, IT.ImageTaskContext())
        tips = list(result.tips)
    out = ["### Task: %s" % task, "", "```", task_references(table, task), "```", "", "**Fields**", ""]
    for f in fields(table, task):
        if f.kind in ("toggle", "language"):
            continue
        tip = field_tooltip(table, task, f)
        out.append("- **%s**: %s" % (f.label, tip or "Optional."))
    if tips:
        out += ["", "**Tips**", ""] + ["- " + t for t in tips]
    return "\n".join(out)


def context_values(table, task, values):
    """{blank of the task: value} from {name on the node: value}. Names the task does not have are ignored (the menu keeps its own key there)."""
    values = values or {}
    return {f.attr: values.get(f.label, f.default) for f in fields(table, task)}


def task_of(choice, default):
    """The task and its values out of what a task menu hands over: a dict with the chosen task under the menu's own name, or just the name."""
    if isinstance(choice, dict):
        values = dict(choice)
        return values.pop("task", default), values
    return (choice or default), {}


# ───────────────────────────────────────────────────────────── building
def video_task(task, length, scene="", style="", soundscape="", music="N/A", **blanks):
    """(prompt, wiring, check) of a video task. `blanks` are the task's own: subject, target, detail, dialogue, language, voice, source_has_audio, use_image."""
    frames = grid.align_frame_count(length)
    kw = dict(subject="", target="", detail="", dialogue="", language="English", voice="", source_has_audio=True, use_image=True)
    kw.update(blanks)
    ctx = T.TaskContext(scene=scene, style=style, soundscape=soundscape, music=music, seconds=frames / grid.FPS, **kw)
    result = T.build_task(task, ctx)
    pictures, videos, audios = G.label_counts(result.specs)
    lint = G.lint_prompt(result.prompt, frames / grid.FPS, pictures, videos, audios)
    return result.prompt, result.wiring_text(), lint.text()


def video_task_from_menu(choice, length, scene="", style="", soundscape="", music="N/A"):
    task, values = task_of(choice, "consistent character")
    return video_task(task, length, scene, style, soundscape, music, **context_values(VIDEO, task, values))


def image_task_from_menu(choice, style_preset=S.NONE, style_notes=""):
    """The still-image task's result (h3i_tasks.ImageTaskResult) out of the task menu, with the chosen style."""
    task, values = task_of(choice, IMAGE_TASKS[0])
    kw = dict(subject="", target="", detail="", style="", texts="", aspect="")
    kw.update(context_values(IMAGE, task, values))
    return S.styled_task(task, IT.ImageTaskContext(**kw), style_preset, style_notes)
