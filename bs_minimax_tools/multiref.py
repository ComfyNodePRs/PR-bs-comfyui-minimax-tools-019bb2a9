# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Several references on one node: the sockets are numbered like the labels of the prompt and one optional text says what each is.

Nothing here needs ComfyUI: the two MultiReference nodes (nodes_multi.py) call these functions with what is connected.

The text is optional. With nothing written, every picture is an appearance reference, every video a source video and every audio a
voice timbre (H3 video), or the first picture is the one being edited and the others are wired and labelled (H3-Image). One line per
reference says more:

    picture 1: a woman in her forties with short silver hair
    picture 2: environment
    audio 1: voice of Subject 1
"""
from __future__ import annotations

import re

from . import h3_grammar as G
from . import h3i_grammar as IG
from . import nodes_image, nodes_refs

PICTURES = tuple("picture_%d" % i for i in range(1, G.MAX_IMAGES + 1))
VIDEOS = tuple("video_%d" % i for i in range(1, G.MAX_VIDEOS + 1))
VIDEO_SOUNDS = tuple("video_%d_sound" % i for i in range(1, G.MAX_VIDEOS + 1))
AUDIOS = tuple("audio_%d" % i for i in range(1, G.MAX_AUDIOS + 1))
IMAGE_PICTURES = tuple("picture_%d" % i for i in range(1, 17))      # 16: what the hosted model takes

SOUNDTRACK_USES = nodes_refs.SOUNDTRACK_USES
DESCRIBE_HELP = ("Write one line per reference, starting with its socket: 'picture 1: a woman with short silver hair', "
                 "'picture 2: environment', 'audio 1: voice of Subject 1'.")

_LINE = re.compile(r"^\s*<?\s*(picture|image|video|audio)\s*[_ ]?\s*(\d+)\s*>?\s*[:=]\s*(.*)$", re.I)
_SUBJECT = re.compile(r"^<?\s*subject\s*[_ ]?(\d+)\s*>?$", re.I)
_OF_SUBJECT = re.compile(r"^(.*?)\s+(?:of|for)\s+<?\s*subject\s*[_ ]?(\d+)\s*>?$", re.I)

# Short words people write for a role. The full role names always work too.
VIDEO_ALIASES = {
    "image": {"first": "first frame", "start": "first frame", "start frame": "first frame", "last": "last frame", "end": "last frame",
              "end frame": "last frame", "character": "appearance", "person": "appearance", "identity": "appearance", "face": "appearance",
              "place": "environment", "set": "environment", "location": "environment", "background": "environment", "prop": "object",
              "product": "object"},
    "video": {"source": "source video", "edit": "source video", "acting": "performance", "continuation": "continuation source",
              "continue": "continuation source", "character": "appearance", "person": "appearance", "layout": "structure",
              "camera move": "camera"},
    "audio": {"voice": "voice timbre", "timbre": "voice timbre", "speech": "exact speech", "exact voice": "exact speech", "sfx": "sound effects",
              "effects": "sound effects", "sound": "sound effects", "track": "soundtrack", "song": "music"},
}
IMAGE_ALIASES = {"base": "edit base", "edit": "edit base", "source": "edit base", "person": "character", "face": "character",
                 "identity": "character", "prop": "object", "product": "object", "clothes": "garment", "clothing": "garment",
                 "outfit": "garment", "place": "environment", "set": "environment", "location": "environment", "background": "environment",
                 "logo": "text / logo", "text": "text / logo", "colour": "palette", "color": "palette", "colours": "palette", "colors": "palette",
                 "composition": "layout", "finish": "material"}


def _lines(text):
    """(line number, kind, socket number, the text after the colon) for every line that says something."""
    out = []
    for number, raw in enumerate(str(text or "").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        found = _LINE.match(line)
        if not found:
            raise ValueError("line %d of the description is not understood: '%s'. %s" % (number, line[:80], DESCRIBE_HELP))
        kind = found.group(1).lower()
        out.append((number, "image" if kind in ("picture", "image") else kind, int(found.group(2)), found.group(3).strip()))
    return out


def _socket(kind, number):
    return "%s_%d" % ("picture" if kind == "image" else kind, number)


def _role(word, roles, aliases):
    word = " ".join(str(word).lower().replace("_", " ").split())
    for role in roles:
        if word == role.lower():
            return role
    return aliases.get(word) if aliases.get(word) in roles else None


# ───────────────────────────────────────────────────────────── H3 video (Ref2VA)
def parse_video_describe(text):
    """{(kind, socket number): {'role', 'subject', 'retention', 'text'}} from the description text of the video node."""
    out = {}
    for number, kind, index, rest in _lines(text):
        if (kind, index) in out:
            raise ValueError("line %d of the description: %s is described twice." % (number, _socket(kind, index).replace("_", " ")))
        entry = {"role": None, "subject": None, "retention": None, "text": ""}
        allowed = G.AUDIO_RETENTION if kind == "audio" else G.VISUAL_RETENTION
        parts = [p.strip() for p in rest.split(",")]
        while parts and parts[0]:
            word = parts[0]
            subject = _SUBJECT.match(word)
            of_subject = _OF_SUBJECT.match(word)
            if subject:
                entry["subject"] = int(subject.group(1))
            elif of_subject and _role(of_subject.group(1), G.ROLES[kind], VIDEO_ALIASES[kind]) and entry["role"] is None:
                entry["role"], entry["subject"] = _role(of_subject.group(1), G.ROLES[kind], VIDEO_ALIASES[kind]), int(of_subject.group(2))
            elif _role(word, G.ROLES[kind], VIDEO_ALIASES[kind]) and entry["role"] is None:
                entry["role"] = _role(word, G.ROLES[kind], VIDEO_ALIASES[kind])
            elif word.lower().replace(" ", "_") in allowed and entry["retention"] is None:
                entry["retention"] = word.lower().replace(" ", "_")
            else:
                break
            parts.pop(0)
        entry["text"] = ", ".join(p for p in parts if p)
        if entry["subject"] is not None and not 0 <= entry["subject"] <= 9:
            raise ValueError("line %d of the description: subjects go from 1 to 9." % number)
        out[(kind, index)] = entry
    return out


def _named(values, names, what):
    """The connected values in socket order: [(socket number, value)]. Accepts the dict the node hands over or a plain list."""
    if values is None:
        return []
    if isinstance(values, dict):
        unknown = [k for k in values if k not in names]
        if unknown:
            raise ValueError("MultiReference: unknown %s socket '%s'." % (what, unknown[0]))
        return [(names.index(k) + 1, values[k]) for k in names if values.get(k) is not None]
    return [(i, v) for i, v in enumerate(values, start=1) if v is not None]


def video_entries(pictures=None, videos=None, video_sounds=None, audios=None, describe="", video_soundtrack=SOUNDTRACK_USES[0]):
    """(entries for BS H3 Reference Encode, socket of each entry, notes) from what is connected to H3 MultiReference."""
    pictures, videos = _named(pictures, PICTURES, "picture"), _named(videos, VIDEOS, "video")
    sounds, audios = dict(_named(video_sounds, VIDEO_SOUNDS, "video sound")), _named(audios, AUDIOS, "audio")
    described = parse_video_describe(describe)
    connected = {("image", i) for i, _ in pictures} | {("video", i) for i, _ in videos} | {("audio", i) for i, _ in audios}
    notes = ["note: %s is described but nothing is connected to it." % _socket(*key).replace("_", " ") for key in described if key not in connected]
    for index in sounds:
        if ("video", index) not in connected:
            raise ValueError("H3 MultiReference: video_%d_sound is the soundtrack of video_%d, which is not connected. "
                             "For a sound on its own use audio_1." % (index, index))
    if not connected:
        raise ValueError("H3 MultiReference: connect at least one picture, video or audio.")

    # A described person or object is a subject even when its line does not number it: the described pictures count 1, 2, 3 in socket
    # order (skipping the numbers other pictures ask for), so 'audio 1: voice of Subject 1' lands on the first described picture.
    taken = {e["subject"] for (kind, _), e in described.items() if e["subject"] and kind == "image"}
    free = (n for n in range(1, 10) if n not in taken)
    for kind, index in sorted(k for k in described if k in connected):
        entry = described[(kind, index)]
        if entry["subject"] is None and entry["text"] and kind != "audio" and (entry["role"] or "appearance") in ("appearance", "object"):
            entry["subject"] = next(free, 0)

    entries, sockets = [], []

    def add(kind, index, **media):
        d = described.get((kind, index), {})
        made = nodes_refs.make_entries(d.get("role") or "auto", d.get("subject") or 0, d.get("text") or "", d.get("retention") or "auto", "",
                                       video_soundtrack, **media)
        for n, entry in enumerate(made, start=1):
            entries.append(entry)
            sockets.append(_socket(kind, index) + (" [%d/%d]" % (n, len(made)) if len(made) > 1 else ""))

    for index, value in pictures:
        add("image", index, image=value)
    for index, value in videos:
        add("video", index, video=value, audio=sounds.get(index))
    for index, value in audios:
        add("audio", index, audio=value)
    G.assign_labels(nodes_refs.specs_of(entries))          # raises when there are more references than the model takes
    return entries, sockets, notes


def video_label_map(entries, sockets, notes=()):
    """One line per reference: its socket, the label to write in the prompt, and what it is."""
    specs = nodes_refs.specs_of(entries)
    G.assign_labels(specs)
    lines = []
    for spec, socket in zip(specs, sockets):
        what = spec.role + (" of <Subject %d>" % spec.subject if spec.subject else "")
        if spec.subject and G._one_line(spec.subject_desc):
            what += ": " + G._one_line(spec.subject_desc)
        label = spec.labels.get("picture") or spec.labels.get("video") or spec.labels.get("audio")
        lines.append("%-16s %-12s %s" % (socket, label, what))
        if spec.kind == "video" and spec.has_audio:
            lines.append("%-16s %-12s %s of %s" % (socket.split(" ")[0] + "_sound", spec.labels["audio"], spec.audio_role, spec.labels["video"]))
    total = len(specs) + sum(1 for s in specs if s.kind == "video" and s.has_audio)
    if total > G.MAX_FILES:
        lines.append("warning: %d files in total, the hosted model accepts at most %d" % (total, G.MAX_FILES))
    return "\n".join(list(notes) + lines)


# ───────────────────────────────────────────────────────────── H3-Image
def parse_image_describe(text):
    """{socket number: [{'role', 'relation', 'light', 'text', 'keeps', 'changes', 'applies_to'}, ...]} from the description text of the image node.

    After the description, optional parts separated by '|': 'keeps: ...', 'changes: ...', 'to: ...'. A second line for the same picture
    declares one more Subject inside it ('picture 1: the woman' and 'picture 1: object, the dog next to her').
    """
    out = {}
    for number, kind, index, rest in _lines(text):
        if kind != "image":
            raise ValueError("line %d of the description: H3-Image takes pictures only, write 'picture %d: ...'." % (number, index))
        entry = {"role": None, "relation": None, "light": False, "text": "", "keeps": "", "changes": "", "applies_to": "", "line": number}
        head, *extras = [p.strip() for p in rest.split("|")]
        parts = [p.strip() for p in head.split(",")]
        while parts and parts[0]:
            word = parts[0]
            low = " ".join(word.lower().replace("_", " ").split())
            if _role(word, IG.ROLES, IMAGE_ALIASES) and entry["role"] is None:
                entry["role"] = _role(word, IG.ROLES, IMAGE_ALIASES)
            elif low in IG.RELATIONS and entry["relation"] is None:
                entry["relation"] = low
            elif low in ("light", "light detail", "low detail"):
                entry["light"] = True
            else:
                break
            parts.pop(0)
        entry["text"] = ", ".join(p for p in parts if p)
        for extra in extras:
            key, _, value = extra.partition(":")
            key = {"keeps": "keeps", "keep": "keeps", "changes": "changes", "change": "changes", "to": "applies_to", "applies to": "applies_to",
                   "onto": "applies_to"}.get(key.strip().lower())
            if key is None or not value.strip():
                raise ValueError("line %d of the description: after '|' write 'keeps: ...', 'changes: ...' or 'to: ...'." % number)
            entry[key] = value.strip()
        if index in out and not entry["text"]:
            raise ValueError("line %d of the description: picture %d already has a line. A second line adds one more Subject from the same "
                             "picture, so say which element it is: 'picture %d: object, the dog next to her'." % (number, index, index))
        out.setdefault(index, []).append(entry)
    return out


def image_entries(pictures=None, describe=""):
    """(entries for BS H3 Image Encode, socket of each entry, notes) from what is connected to H3 Image MultiReference."""
    pictures = _named(pictures, IMAGE_PICTURES, "picture")
    described = parse_image_describe(describe)
    connected = {i for i, _ in pictures}
    notes = ["note: picture %d is described but nothing is connected to it." % i for i in described if i not in connected]
    if not pictures:
        raise ValueError("H3 Image MultiReference: connect at least one picture. For text to image leave the encode node's refs empty.")
    entries, sockets = [], []
    for position, (index, value) in enumerate(pictures):
        lines = described.get(index)
        if not lines:
            # Nothing written: the first picture is the one being edited; the others are wired and labelled, and define no Subject.
            made = nodes_image.make_entries("edit base" if position == 0 else "object", "", "auto", "", "", "", "full", False, image=value)
            if position:
                for entry in made:
                    entry["ref"].subject = False
        else:
            d = lines[0]
            role = d["role"] or ("edit base" if position == 0 else "object")
            made = nodes_image.make_entries(role, d["text"], d["relation"] or "auto", d["keeps"], d["changes"], d["applies_to"],
                                            "light" if d["light"] else "full", False, image=value)
        for n, entry in enumerate(made, start=1):
            entries.append(entry)
            sockets.append("picture_%d" % index + (" [%d/%d]" % (n, len(made)) if len(made) > 1 else ""))
        for d in (lines or [])[1:]:          # one more Subject inside the same picture
            entries += nodes_image.make_entries(d["role"] or "object", d["text"], d["relation"] or "auto", d["keeps"], d["changes"],
                                                d["applies_to"], "full", True, previous=entries)
            sockets.append("picture_%d (same)" % index)
    return entries, sockets, notes


def image_label_map(entries, sockets, notes=()):
    refs = nodes_image.refs_of(entries)
    lines = []
    for ref, socket in zip(refs, sockets):
        line = "%-16s <Picture %d>" % (socket, ref.picture)
        if ref.subject:
            line += "  <Subject %d>  %s, %s" % (ref.subject_index, ref.role, ref.resolved_relation())
        else:
            line += "  no Subject (describe it to use it in an edit brief)"
        if ref.description:
            line += ": " + IG._one_line(ref.description)
        lines.append(line)
    lines.append("<Picture 1> is the picture being edited." if refs and refs[0].role == "edit base" else "No picture is marked as the one being edited.")
    return "\n".join(list(notes) + lines)
