# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""MiniMax H3 prompt grammar: labels, the base (T2VA/I2VA/FL2VA/L2VA) prompt, the six-section Ref2VA
prompt, and a linter.

Pure Python, no torch and no ComfyUI imports. The wording of every fixed line follows the official
h3-prompt-writing guide (base-en / ref-en); the reference numbering follows ComfyUI core
(MiniMaxH3ReferenceToVideo): images first, then videos with each soundtrack's <Audio j> emitted right
before its <Video k>, then standalone audio.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

LANGUAGES = ("English", "Spanish", "Chinese", "French", "German", "Italian", "Japanese", "Korean",
             "Portuguese", "Russian", "Arabic")

BASE_FIELDS = ("integrated_multimodal_description", "overall_soundscape", "non_diegetic_music")
REF_FIELDS = ("subject_definitions", "summary", "retention_analysis", "detailed_description",
              "overall_soundscape", "non_diegetic_music")
BASE_MODES = ("t2va", "i2va", "fl2va", "l2va")

TASK_TYPES = ("video editing", "video continuation", "keyframe completion", "reference generation",
              "audio reference", "audio reuse")
VISUAL_RETENTION = ("fully_preserved", "partially_preserved", "attribute_transfer", "weak_reference")
AUDIO_RETENTION = ("fully_copy", "partially_copy", "reference", "weak_reference")

MAX_IMAGES, MAX_VIDEOS, MAX_AUDIOS, MAX_FILES = 9, 3, 3, 12
MAX_PROMPT_CHARS = 7000


# ───────────────────────────────────────────────────────────── small helpers
def fmt_ts(seconds: float) -> str:
    """Cut time as the guide writes it: MM:SS.mmm."""
    ms = int(round(max(0.0, float(seconds)) * 1000))
    return "%02d:%02d.%03d" % (ms // 60000, (ms // 1000) % 60, ms % 1000)


def parse_ts(text: str) -> float:
    m = re.fullmatch(r"(\d+):(\d{2})(?:\.(\d{1,3}))?", text.strip())
    if not m:
        raise ValueError("not a MM:SS.mmm time: %r" % (text,))
    return int(m.group(1)) * 60 + int(m.group(2)) + (int((m.group(3) or "0").ljust(3, "0")) / 1000.0)


_STARTERS = {"a", "an", "the", "in", "on", "at", "from", "inside", "outside", "one", "two", "three", "close", "medium",
             "wide", "extreme", "over", "under", "low", "high", "aerial", "handheld", "continue", "generate", "this", "that",
             "her", "his", "their", "its", "as", "while", "after", "before", "behind", "seen", "shot"}


def _lower_first(text: str) -> str:
    """Lowercase the first letter when the first word is an ordinary sentence opener (not a name or a label)."""
    t = text.lstrip()
    m = re.match(r"[A-Za-z]+", t)
    if m and m.group(0).lower() in _STARTERS:
        return t[0].lower() + t[1:]
    return t


def _clean(text) -> str:
    return re.sub(r"[ \t]+", " ", (text or "").replace("\r", "")).strip()


def _one_line(text) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


# ───────────────────────────────────────────────────────────── camera
CAMERA_MOVES = {
    "static": "holds a static shot", "zoom in": "zooms in", "zoom out": "zooms out",
    "push in": "pushes in", "pull out": "pulls out", "pan left": "pans left", "pan right": "pans right",
    "tilt up": "tilts up", "tilt down": "tilts down", "truck left": "trucks left", "truck right": "trucks right",
    "pedestal up": "pedestals up", "pedestal down": "pedestals down", "arc left": "arcs left", "arc right": "arcs right",
    "tracking": "tracks the subject", "roll clockwise": "rolls clockwise", "roll counterclockwise": "rolls counterclockwise",
    "shake": "shakes", "pov": "shows the subject's point of view",
}
AMPLITUDES = ("", "small", "large")
SPEEDS = ("", "slow", "fast")


def camera_clause(move: str, amplitude: str = "", speed: str = "", tail: str = "") -> str:
    """'The camera pushes in with small amplitude at slow speed toward the letter.' (amplitude, then speed)."""
    if move not in CAMERA_MOVES:
        raise ValueError("unknown camera move %r" % (move,))
    out = "The camera " + CAMERA_MOVES[move]
    if move != "static":
        if amplitude:
            out += " with %s amplitude" % amplitude
        if speed:
            out += " at %s speed" % speed
    tail = _one_line(tail).rstrip(".")
    if tail:
        out += tail if tail.startswith(",") else " " + tail
    return out + "."


# ───────────────────────────────────────────────────────────── dialogue
def speaker_tag(ids) -> str:
    if isinstance(ids, int):
        ids = [ids]
    return "(" + ",".join("S%d" % int(i) for i in ids) + ")"


def dialogue_line(speaker: str, speaker_id=1, text: str = "", language: str = "English", voiceover: bool = False,
                  action: str = "", delivery: str = "", verb: str = "says") -> str:
    """One spoken line in guide form.

    on screen: 'The young woman with a quiet, breathy voice (S1) says: <d>[English] ...</d>'
    voiceover: 'The man (S1) says in an off-screen voiceover: <d>[English] ...</d> while their lips remain completely closed.'
    `speaker` may be a description or a label such as '<Subject 3>'. `delivery` ('in a calm, low voice') goes
    after the verb, `action` ('places a loaf on the counter') before it. Only the language tag and the literal
    words go inside <d>.
    """
    speaker, text = _one_line(speaker), _one_line(text)
    if not speaker:
        raise ValueError("a dialogue line needs a speaker description or <Subject N>")
    if not text:
        raise ValueError("a dialogue line needs the spoken text")
    if "<d>" in text or "</d>" in text:
        raise ValueError("write only the spoken words: the <d> tags are added for you")
    head = "%s %s" % (speaker, speaker_tag(speaker_id))
    action = _one_line(action).rstrip(".,")
    if action:
        head += " %s and" % action
    if voiceover:
        head += " says in an off-screen voiceover"
    else:
        head += " " + (verb or "says")
        delivery = _one_line(delivery).rstrip(".,:")
        if delivery:
            head += " " + delivery
    line = "%s: <d>[%s] %s</d>" % (head, language, text)
    if voiceover:
        line += " while their lips remain completely closed."
    return line[0].upper() + line[1:] if not line.startswith("<") else line


# ───────────────────────────────────────────────────────────── shots
@dataclass
class Shot:
    body: str
    cut_time: float | None = None   # seconds; ignored for the first shot
    cut_phrase: str = ""            # '', or e.g. 'the camera cuts to' to prepend when the body does not say it


def _shot_text(i: int, shot: Shot, style: str = "", label_brackets: bool = True) -> str:
    body = _one_line(shot.body)
    if i == 0:
        style = _one_line(style).rstrip(".,")
        if style:
            body = "%s, %s" % (style, _lower_first(body))
        return "[Shot 1] %s" % body
    if shot.cut_time is None:
        raise ValueError("shot %d needs a cut time (only the first shot has none)" % (i + 1))
    phrase = _one_line(shot.cut_phrase)
    if phrase:
        body = "%s %s" % (phrase, _lower_first(body))
    else:
        body = _lower_first(body)
    return "[Shot %d] At %s, %s" % (i + 1, fmt_ts(shot.cut_time), body)


def shots_text(shots, style: str = "", sep: str = " ") -> str:
    shots = list(shots)
    if not shots:
        raise ValueError("at least one shot is needed")
    return sep.join(_shot_text(i, s, style if i == 0 else "") for i, s in enumerate(shots))


def check_shot_times(shots, duration: float | None, min_shot: float = 1.2):
    """Warnings for cut times: strictly increasing, inside the clip, shots not too short."""
    warns, prev = [], 0.0
    shots = list(shots)
    for i, s in enumerate(shots[1:], start=2):
        t = s.cut_time
        if t is None:
            warns.append("shot %d has no cut time" % i)
            continue
        if t <= prev:
            warns.append("shot %d cuts at %s, not after the previous cut" % (i, fmt_ts(t)))
        elif t - prev < min_shot:
            warns.append("shot %d starts only %.2f s after the previous one (under %.1f s shots tend to be skipped)" % (i, t - prev, min_shot))
        if duration is not None and t >= duration:
            warns.append("shot %d cuts at %s, past the clip's %.2f s" % (i, fmt_ts(t), duration))
        prev = t
    if duration is not None and len(shots) > 1 and shots[-1].cut_time is not None and 0 < duration - shots[-1].cut_time < min_shot:
        warns.append("the last shot only lasts %.2f s" % (duration - shots[-1].cut_time))
    return warns


# ───────────────────────────────────────────────────────────── base prompt
def instruction_line(mode: str, duration_text: str = "", last_shot: int = 1) -> str:
    """The fixed first line of an I2VA / FL2VA / L2VA prompt ('' for T2VA)."""
    if mode == "t2va":
        return ""
    if mode == "i2va":
        return "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
    if not re.fullmatch(r"\d+\.\d{2}", duration_text or ""):
        raise ValueError("%s needs the clip duration with two decimals (e.g. 5.17), got %r" % (mode, duration_text))
    if mode == "fl2va":
        return ("How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the "
                "0.00-second mark of the target video; Picture 2 (from Shot %d) aligns with the %s-second mark of "
                "the target video." % (last_shot, duration_text))
    if mode == "l2va":
        return ("How the reference pictures align with the target video — <Picture 1> (from [Shot %d]) aligns with "
                "the %s-second mark of the target video." % (last_shot, duration_text))
    raise ValueError("unknown base mode %r" % (mode,))


def base_mode_for(has_first: bool, has_last: bool) -> str:
    if has_first and has_last:
        return "fl2va"
    if has_first:
        return "i2va"
    if has_last:
        return "l2va"
    return "t2va"


def build_base_prompt(mode: str, shots, soundscape: str, music: str = "N/A", style: str = "", duration_text: str = "") -> str:
    """Official layout: optional instruction line, blank line, then the three fields one per line."""
    shots = list(shots)
    lines = []
    ins = instruction_line(mode, duration_text, len(shots))
    if ins:
        lines += [ins, ""]
    lines.append("integrated_multimodal_description: " + shots_text(shots, style))
    lines.append("overall_soundscape: " + (_one_line(soundscape) or "Natural room tone consistent with the scene."))
    lines.append("non_diegetic_music: " + (_one_line(music) or "N/A"))
    return "\n".join(lines)


# ───────────────────────────────────────────────────────────── references and labels
IMAGE_ROLES = ("appearance", "first frame", "last frame", "keyframe", "environment", "object", "style", "look")
VIDEO_ROLES = ("source video", "motion", "performance", "camera", "structure", "continuation source", "appearance")
AUDIO_ROLES = ("voice timbre", "exact speech", "soundtrack", "music", "sound effects")
ROLES = {"image": IMAGE_ROLES, "video": VIDEO_ROLES, "audio": AUDIO_ROLES}
ALL_ROLES = tuple(dict.fromkeys(IMAGE_ROLES + VIDEO_ROLES + AUDIO_ROLES))


@dataclass
class RefSpec:
    """One reference as the prompt sees it (no media).

    kind: 'image' | 'video' | 'audio'. A video with `has_audio` carries its own soundtrack, which takes an
    <Audio j> label of its own. `subject` > 0 binds the reference to <Subject N>; `subject_desc` is that
    subject's short description ('the elderly sailor'). `role` says what the reference provides.
    """
    kind: str
    role: str = ""
    subject: int = 0
    subject_desc: str = ""
    retention: str = "auto"
    note: str = ""
    has_audio: bool = False
    audio_role: str = "soundtrack"      # role of a video's own soundtrack
    audio_retention: str = "auto"
    labels: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in ROLES:
            raise ValueError("reference kind must be image, video or audio, got %r" % (self.kind,))
        if not self.role:
            self.role = ROLES[self.kind][0]


def assign_labels(specs):
    """Fill spec.labels with 'picture' / 'video' / 'audio' in the order ComfyUI core presents them.

    Returns the specs reordered as core iterates them: all images, all videos, all standalone audio.
    """
    specs = list(specs)
    images = [s for s in specs if s.kind == "image"]
    videos = [s for s in specs if s.kind == "video"]
    audios = [s for s in specs if s.kind == "audio"]
    if len(images) > MAX_IMAGES:
        raise ValueError("MiniMax H3 takes at most %d reference images, got %d" % (MAX_IMAGES, len(images)))
    if len(videos) > MAX_VIDEOS:
        raise ValueError("MiniMax H3 takes at most %d reference videos, got %d" % (MAX_VIDEOS, len(videos)))
    if len(audios) > MAX_AUDIOS:
        raise ValueError("MiniMax H3 takes at most %d standalone reference audios, got %d" % (MAX_AUDIOS, len(audios)))
    for i, s in enumerate(images, start=1):
        s.labels = {"picture": "<Picture %d>" % i}
    a = 0
    for k, s in enumerate(videos, start=1):
        s.labels = {"video": "<Video %d>" % k}
        if s.has_audio:
            a += 1
            s.labels["audio"] = "<Audio %d>" % a
    for s in audios:
        a += 1
        s.labels = {"audio": "<Audio %d>" % a}
    return images + videos + audios


def label_counts(specs):
    specs = list(specs)
    return (sum(1 for s in specs if s.kind == "image"), sum(1 for s in specs if s.kind == "video"),
            sum(1 for s in specs if s.kind == "audio") + sum(1 for s in specs if s.kind == "video" and s.has_audio))


def label_map_text(specs) -> str:
    """Human-readable wiring table: which slot, which label, what it is."""
    ordered = assign_labels(specs)
    lines, counters = [], {"image": 0, "video": 0, "audio": 0}
    for s in ordered:
        idx = counters[s.kind]
        counters[s.kind] += 1
        what = s.role + (" of <Subject %d>" % s.subject if s.subject else "")
        if s.kind == "image":
            lines.append("ref_image_%d -> %s  (%s)" % (idx, s.labels["picture"], what))
        elif s.kind == "video":
            lines.append("ref_video_%d -> %s  (%s)" % (idx, s.labels["video"], what))
            if s.has_audio:
                lines.append("ref_video_audio_%d -> %s  (%s of %s)" % (idx, s.labels["audio"], s.audio_role, s.labels["video"]))
        else:
            lines.append("ref_audio_%d -> %s  (%s)" % (idx, s.labels["audio"], what))
    total = len(ordered) + sum(1 for s in ordered if s.kind == "video" and s.has_audio)
    if total > MAX_FILES:
        lines.append("warning: %d files in total, the hosted model accepts at most %d" % (total, MAX_FILES))
    return "\n".join(lines) if lines else "(no references)"


def infer_task_types(specs):
    """Task-type prefix for the summary, in the order the official examples use."""
    found = set()
    for s in specs:
        r = s.role
        if s.kind == "image":
            found.add("keyframe completion" if r in ("first frame", "last frame", "keyframe") else "reference generation")
        elif s.kind == "video":
            if r == "source video":
                found.add("video editing")
            elif r == "continuation source":
                found.add("video continuation")
            else:
                found.add("reference generation")
            if s.has_audio:
                found.add("audio reuse" if _audio_marker(s.audio_role, s.audio_retention) in ("fully_copy", "partially_copy") else "audio reference")
        else:
            found.add("audio reuse" if _audio_marker(r, s.retention) in ("fully_copy", "partially_copy") else "audio reference")
    return [t for t in TASK_TYPES if t in found]


def task_prefix(types) -> str:
    types = [t for t in TASK_TYPES if t in set(types)]
    return "[%s]" % " + ".join(types) if types else ""


def _audio_marker(role: str, retention: str) -> str:
    if retention and retention != "auto":
        return retention
    return {"exact speech": "fully_copy", "soundtrack": "fully_copy", "voice timbre": "reference",
            "music": "reference", "sound effects": "reference"}.get(role, "reference")


def _visual_marker(spec: RefSpec) -> str:
    if spec.retention and spec.retention != "auto":
        return spec.retention
    if spec.kind == "image":
        return {"style": "weak_reference", "look": "weak_reference", "environment": "partially_preserved"}.get(spec.role, "fully_preserved")
    return {"source video": "partially_preserved", "continuation source": "fully_preserved", "motion": "attribute_transfer",
            "performance": "attribute_transfer", "camera": "attribute_transfer", "structure": "attribute_transfer"}.get(spec.role, "fully_preserved")


_DEFAULT_NOTES = {
    ("image", "appearance"): "identity, face, hair and clothing are retained.",
    ("image", "object"): "shape, colour and surface details are retained.",
    ("image", "environment"): "location, layout, palette and lighting are retained.",
    ("image", "style"): "only the rendering style and palette are followed.",
    ("image", "look"): "only materials, lighting and colour are followed.",
    ("image", "first frame"): "used exactly as the first frame of the target video.",
    ("image", "last frame"): "used exactly as the last frame of the target video.",
    ("image", "keyframe"): "used as a concrete frame of the target video.",
    ("video", "source video"): "composition, motion, timing and setting are kept; only the described change is applied.",
    ("video", "continuation source"): "the target video continues from its last moment with the same subjects, setting and light.",
    ("video", "motion"): "body motion, rhythm and timing only; its performer and location are ignored.",
    ("video", "performance"): "gestures, facial acting and timing only; wardrobe, room and lighting are ignored.",
    ("video", "camera"): "camera path, framing changes and pacing only; its subjects and location are ignored.",
    ("video", "structure"): "layout, geometry and timing only; its untextured look is not shown.",
    ("video", "appearance"): "identity, face, hair and clothing are retained.",
}


def _audio_note(label: str, marker: str, role: str, subject: int) -> str:
    who = "<Subject %d>" % subject if subject else "the target video"
    if marker == "fully_copy":
        return "%s is reused 1:1 as the target video's complete final audio track." % label
    if marker == "partially_copy":
        return "part of %s is copied; other sounds are added or replaced as described." % label
    if role == "voice timbre":
        return "its vocal timbre guides the voice of %s without copying the original signal." % who
    if role == "music":
        return "only its musical style, tempo and instrumentation are followed."
    return "only its sound texture and atmosphere are followed."


def _join_and(parts):
    parts = list(parts)
    if len(parts) <= 1:
        return "".join(parts)
    if len(parts) == 2:
        return " and ".join(parts)
    return ", ".join(parts[:-1]) + ", and " + parts[-1]


def subject_definitions(specs, extra: str = "") -> str:
    """One line per subject, then one line per reference that is not a subject, then audio roles."""
    ordered = assign_labels(specs)
    lines, subjects = [], {}
    for s in ordered:
        if s.subject and s.kind != "audio":
            subjects.setdefault(s.subject, []).append(s)
    for sid in sorted(subjects):
        refs = subjects[sid]
        desc = next((_one_line(r.subject_desc) for r in refs if _one_line(r.subject_desc)), "the subject")
        desc = desc.rstrip(".")
        pics = [r.labels["picture"] for r in refs if r.kind == "image" and r.role in ("appearance", "object", "environment")]
        vids_app = [r.labels["video"] for r in refs if r.kind == "video" and r.role in ("appearance", "source video", "continuation source")]
        movers = [r for r in refs if r.kind == "video" and r.role in ("motion", "performance")]
        looks = pics + vids_app
        if looks and not movers:
            lines.append("<Subject %d> is %s %s %s." % (sid, desc, "depicted in" if pics and not vids_app else "in", _join_and(looks)))
        elif looks and movers:
            clauses = ["whose appearance comes from %s" % _join_and(looks)]
            clauses += ["whose %s comes from %s" % ("motion" if r.role == "motion" else "performance", r.labels["video"]) for r in movers]
            lines.append("<Subject %d> is %s %s." % (sid, desc, " and ".join(clauses)))
        elif movers:
            clauses = ["whose %s comes from %s" % ("motion" if r.role == "motion" else "performance", r.labels["video"]) for r in movers]
            lines.append("<Subject %d> is %s %s." % (sid, desc, " and ".join(clauses)))
        else:
            lab = _join_and([r.labels.get("picture") or r.labels.get("video") for r in refs])
            lines.append("<Subject %d> is %s, related to %s." % (sid, desc, lab))
    for s in ordered:
        if s.kind == "audio" or s.subject:
            continue
        lab = s.labels.get("picture") or s.labels.get("video")
        text = {
            "first frame": "%s is the first frame of the target video.",
            "last frame": "%s is the last frame of the target video.",
            "keyframe": "%s is a keyframe of the target video.",
            "style": "%s is the visual style reference.",
            "look": "%s is the look reference for materials, lighting and colour.",
            "environment": "%s shows the environment of the target video.",
            "object": "%s shows an object that appears in the target video.",
            "appearance": "%s is an appearance reference.",
            "source video": "%s is the source video being edited.",
            "continuation source": "%s is the source video being continued.",
            "motion": "%s is the motion reference.",
            "performance": "%s is the performance reference.",
            "camera": "%s is the camera-movement reference.",
            "structure": "%s is the structure video that defines layout and timing.",
        }.get(s.role, "%s is a reference.")
        lines.append(text % lab)
    for s in ordered:
        lab = s.labels.get("audio")
        if not lab:
            continue
        role = s.role if s.kind == "audio" else s.audio_role
        subj = s.subject if s.kind == "audio" else 0
        if role == "voice timbre":
            lines.append("%s is the voice-timbre reference for %s." % (lab, "<Subject %d> (S%d)" % (subj, subj) if subj else "the speaker (S1)"))
        elif role == "exact speech":
            lines.append("%s is the exact speech of %s." % (lab, "<Subject %d> (S%d)" % (subj, subj) if subj else "the speaker (S1)"))
        elif role == "soundtrack" and s.kind == "video":
            lines.append("%s is the original soundtrack of %s." % (lab, s.labels["video"]))
        elif role == "soundtrack":
            lines.append("%s is the complete audio track of the target video." % lab)
        elif role == "music":
            lines.append("%s is the music reference." % lab)
        else:
            lines.append("%s is the sound-effects reference." % lab)
    extra = _clean(extra)
    if extra:
        lines.append(extra)
    return "\n".join(lines)


def retention_analysis(specs, shot_count: int = 1, extra: str = "") -> str:
    """One entry per subject, per non-subject visual reference and per audio label."""
    ordered = assign_labels(specs)
    shots = ", ".join("[Shot %d]" % i for i in range(1, max(1, shot_count) + 1))
    lines, done = [], set()
    for s in ordered:
        if s.kind == "audio":
            continue
        marker = _visual_marker(s)
        note = _one_line(s.note) or _DEFAULT_NOTES.get((s.kind, s.role), "retained as described.")
        if s.subject and s.role in ("appearance", "object", "environment"):
            if s.subject in done:
                continue
            done.add(s.subject)
            lines.append("<Subject %d> (appears in %s): %s - %s" % (s.subject, shots, marker, note))
        else:
            lab = s.labels.get("picture") or s.labels.get("video")
            lines.append("%s: %s - %s" % (lab, marker, note))
    for s in ordered:
        lab = s.labels.get("audio")
        if not lab:
            continue
        role = s.role if s.kind == "audio" else s.audio_role
        marker = _audio_marker(role, s.retention if s.kind == "audio" else s.audio_retention)
        note = (_one_line(s.note) if s.kind == "audio" else "") or _audio_note(lab, marker, role, s.subject if s.kind == "audio" else 0)
        lines.append("%s: %s - %s" % (lab, marker, note))
    extra = _clean(extra)
    if extra:
        lines.append(extra)
    return "\n".join(lines)


def build_reference_prompt(specs, summary: str, shots, soundscape: str, music: str = "N/A", style: str = "",
                           task_types=None, extra_definitions: str = "", extra_retention: str = "") -> str:
    """The six sections, in order, in the layout of the official complete example."""
    specs, shots = list(specs), list(shots)
    ordered = assign_labels(specs)
    types = list(task_types) if task_types else infer_task_types(ordered)
    summary = _one_line(summary)
    if "video editing" in types:
        src = next((s.labels["video"] for s in ordered if s.kind == "video" and s.role == "source video"), None)
        opener = "The target video is an edited version of %s." % (src or "<Video 1>")
        if not summary.startswith("The target video is an edited version of"):
            summary = (opener + " " + summary).strip()
    prefix = task_prefix(types)
    detail_lines = []
    style = _one_line(style)
    if style:
        detail_lines.append(style if style.endswith(".") else style + ".")
    detail_lines += [_shot_text(i, s) for i, s in enumerate(shots)]
    parts = [
        "subject_definitions:\n" + subject_definitions(ordered, extra_definitions),
        "summary:\n" + ("%s %s" % (prefix, summary)).strip(),
        "retention_analysis:\n" + retention_analysis(ordered, len(shots), extra_retention),
        "detailed_description:\n" + "\n".join(detail_lines),
        "overall_soundscape:\n" + (_one_line(soundscape) or "Natural room tone consistent with the scene."),
        "non_diegetic_music:\n" + (_one_line(music) or "N/A"),
    ]
    return "\n\n".join(parts)


# ───────────────────────────────────────────────────────────── linter
@dataclass
class LintResult:
    errors: list
    warnings: list
    info: list

    @property
    def ok(self) -> bool:
        return not self.errors

    def text(self) -> str:
        out = ["OK: no blocking problems" if self.ok else "%d ERROR(S)" % len(self.errors)]
        out += ["ERROR  " + e for e in self.errors]
        out += ["warn   " + w for w in self.warnings]
        out += ["info   " + i for i in self.info]
        return "\n".join(out)


_RX_FIELD = re.compile(r"(?m)^\s*(%s)\s*:" % "|".join(sorted(set(BASE_FIELDS + REF_FIELDS), key=len, reverse=True)))
_RX_LABEL = re.compile(r"<(Picture|Video|Audio|Subject) (\d+)>")
_RX_SHOT = re.compile(r"\[Shot (\d+)\](\s+At\s+(\d+:\d{2}(?:\.\d{1,3})?))?")
_RX_NEG = re.compile(r"\b(no|without|never|don't|do not|doesn't|isn't|aren't)\b\s+\w+", re.I)


def split_sections(prompt: str) -> dict:
    """{'_head': text before the first field, field: content, ...} preserving field order in '_order'."""
    out, order = {}, []
    matches = list(_RX_FIELD.finditer(prompt))
    out["_head"] = prompt[:matches[0].start()].strip() if matches else prompt.strip()
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(prompt)
        out[m.group(1)] = prompt[m.end():end].strip()
        order.append(m.group(1))
    out["_order"] = order
    return out


def detect_format(prompt: str) -> str:
    order = split_sections(prompt)["_order"]
    if "subject_definitions" in order or "retention_analysis" in order or "detailed_description" in order:
        return "ref"
    if "integrated_multimodal_description" in order:
        return "base"
    return "free"


def lint_prompt(prompt: str, duration: float | None = None, pictures: int | None = None, videos: int | None = None,
                audios: int | None = None, min_shot: float = 1.2) -> LintResult:
    """Check a finished prompt against the guide's hard rules and the common failure modes.

    `pictures` / `videos` / `audios` are how many of each label the wiring provides (None = unknown).
    """
    res = LintResult([], [], [])
    prompt = prompt or ""
    if not prompt.strip():
        res.errors.append("the prompt is empty")
        return res
    sec = split_sections(prompt)
    fmt = detect_format(prompt)
    res.info.append("format: %s" % {"ref": "Ref2VA six sections", "base": "base three fields", "free": "free-form (no section names)"}[fmt])

    # sections and their order
    if fmt != "free":
        wanted = REF_FIELDS if fmt == "ref" else BASE_FIELDS
        present = [f for f in sec["_order"] if f in wanted]
        for f in wanted:
            if f not in present:
                res.errors.append("missing section '%s:'" % f)
        if present != [f for f in wanted if f in present]:
            res.errors.append("sections out of order: expected %s" % ", ".join(wanted))
        for f in set(sec["_order"]):
            if sec["_order"].count(f) > 1:
                res.errors.append("section '%s:' appears more than once" % f)
        if fmt == "base" and any(f in sec["_order"] for f in ("subject_definitions", "summary", "retention_analysis")):
            res.warnings.append("mixes base fields with Ref2VA sections")

    # labels
    used = {"Picture": set(), "Video": set(), "Audio": set(), "Subject": set()}
    for kind, n in _RX_LABEL.findall(prompt):
        used[kind].add(int(n))
    for kind, have in (("Picture", pictures), ("Video", videos), ("Audio", audios)):
        if have is None:
            continue
        for n in sorted(used[kind]):
            if n > have or n < 1:
                res.errors.append("<%s %d> is used but only %d %s label(s) are connected" % (kind, n, have, kind.lower()))
        for n in range(1, have + 1):
            if n not in used[kind]:
                res.warnings.append("<%s %d> is connected but never named in the prompt" % (kind, n))
    for bad in re.findall(r"<(?:picture|video|audio|subject)[ _]?\d+>", prompt):
        if not _RX_LABEL.fullmatch(bad):
            res.errors.append("malformed label %s (write it as <Picture 1>, <Video 1>, <Audio 1>, <Subject 1>)" % bad)
    if fmt == "ref" and used["Subject"]:
        defined = {int(n) for n in re.findall(r"(?m)^\s*<Subject (\d+)> is\b", sec.get("subject_definitions", ""))}
        for n in sorted(used["Subject"] - defined):
            res.errors.append("<Subject %d> is used but not defined in subject_definitions" % n)
    if fmt == "base" and (used["Video"] or used["Audio"] or used["Subject"]):
        res.warnings.append("a base prompt only knows <Picture N>; <Video>, <Audio> and <Subject> belong to Ref2VA")

    # dialogue
    opens, closes = len(re.findall(r"<d>", prompt)), len(re.findall(r"</d>", prompt))
    if opens != closes:
        res.errors.append("unbalanced dialogue tags: %d <d> and %d </d>" % (opens, closes))
    for body in re.findall(r"<d>(.*?)</d>", prompt, re.S):
        if not re.match(r"\s*\[[A-Za-z][A-Za-z ]*\]", body):
            res.errors.append("dialogue without a language tag: <d>%s</d> (write <d>[English] ...</d>)" % body.strip()[:40])
        elif not re.sub(r"^\s*\[[^\]]*\]", "", body).strip():
            res.errors.append("empty dialogue block")
    if opens and not re.search(r"\(S\d+(?:,S\d+)*\)", prompt):
        res.warnings.append("there is dialogue but no speaker id such as (S1)")
    if fmt == "ref":
        ra = sec.get("retention_analysis", "")
        if "<d>" in ra or re.search(r"\(S\d+\)", ra):
            res.warnings.append("retention_analysis should carry no dialogue and no speaker ids")
        for f in ("overall_soundscape", "non_diegetic_music"):
            if "<d>" in sec.get(f, ""):
                res.warnings.append("dialogue belongs in detailed_description, not in %s" % f)
        if re.search(r"\bvideo editing\b", sec.get("summary", "")[:120]) and "The target video is an edited version of <Video" not in sec.get("summary", ""):
            res.errors.append("a [video editing] summary must begin: The target video is an edited version of <Video N>.")
        m = re.match(r"\s*\[([^\]]*)\]", sec.get("summary", ""))
        if not m:
            res.warnings.append("summary has no task-type prefix such as [reference generation]")
        else:
            for t in [x.strip() for x in m.group(1).split("+")]:
                if t not in TASK_TYPES:
                    res.errors.append("unknown task type '%s' (use: %s)" % (t, ", ".join(TASK_TYPES)))
        for line in [ln for ln in ra.splitlines() if ln.strip()]:
            mk = re.search(r":\s*([a-z_]+)\s*-", line)
            if mk and mk.group(1) not in VISUAL_RETENTION + AUDIO_RETENTION:
                res.errors.append("unknown retention marker '%s'" % mk.group(1))
            elif mk and line.lstrip().startswith("<Audio") and mk.group(1) not in AUDIO_RETENTION:
                res.errors.append("%s uses a visual marker; audio takes fully_copy, partially_copy, reference or weak_reference" % line.split(":")[0].strip())
            elif mk and not line.lstrip().startswith("<Audio") and mk.group(1) not in VISUAL_RETENTION:
                res.errors.append("%s uses an audio marker; pictures, videos and subjects take fully_preserved, partially_preserved, attribute_transfer or weak_reference" % line.split(":")[0].split("(")[0].strip())

    # shots and times
    body_field = "detailed_description" if fmt == "ref" else "integrated_multimodal_description"
    body = sec.get(body_field, prompt if fmt == "free" else "")
    shots = [(int(n), t) for n, _, t in _RX_SHOT.findall(body)]
    seen, expected, prev = [], 1, 0.0
    for n, t in shots:
        if n in seen:
            continue                      # later mentions of an earlier shot ("from Shot 1") are fine
        if n != expected:
            res.errors.append("shot numbers are not sequential: found [Shot %d], expected [Shot %d]" % (n, expected))
            expected = n
        seen.append(n)
        expected += 1
        if n == 1 and t:
            res.warnings.append("[Shot 1] should not carry a cut time")
        if n > 1:
            if not t:
                res.errors.append("[Shot %d] needs a cut time: [Shot %d] At MM:SS.mmm, ..." % (n, n))
                continue
            sec_t = parse_ts(t)
            if sec_t <= prev:
                res.errors.append("[Shot %d] cuts at %s, not after the previous cut" % (n, t))
            elif sec_t - prev < min_shot:
                res.warnings.append("[Shot %d] starts %.2f s after the previous cut (very short shots tend to be skipped)" % (n, sec_t - prev))
            if duration is not None and sec_t >= duration:
                res.errors.append("[Shot %d] cuts at %s, past the clip's %.2f s" % (n, t, duration))
            prev = sec_t
    if fmt != "free" and body and not shots:
        res.warnings.append("%s has no [Shot 1]" % body_field)
    if duration is not None:
        for a, b in re.findall(r"From (\d+:\d{2}(?:\.\d{1,3})?) to (\d+:\d{2}(?:\.\d{1,3})?)", prompt):
            if parse_ts(b) > duration + 0.05:
                res.errors.append("a beat runs to %s, past the clip's %.2f s" % (b, duration))
            if parse_ts(a) >= parse_ts(b):
                res.errors.append("a beat runs backwards: From %s to %s" % (a, b))
        for mark in re.findall(r"aligns with the (\d+\.\d+)-second mark", sec["_head"]):
            if float(mark) > 0.001 and abs(float(mark) - duration) > 0.021:
                res.errors.append("the instruction line says %s s but the clip lasts %.2f s" % (mark, duration))
        for said in re.findall(r"\b(\d+(?:\.\d+)?)[- ]second\b(?!\s+mark)", prompt):
            if abs(float(said) - duration) > 0.6:
                res.warnings.append("the text mentions %s seconds but the clip lasts %.2f s" % (said, duration))
    head = sec["_head"]
    if head and fmt == "base":
        first = head.splitlines()[0]
        if not (first.startswith("For the target video, at 0.00 seconds") or first.startswith("How the reference pictures align")):
            res.warnings.append("text before the fields is not one of the three official instruction lines")
        for mark in re.findall(r"(\d+\.\d+)-second mark", head):
            if not re.fullmatch(r"\d+\.\d{2}", mark):
                res.errors.append("the second mark %s must have exactly two decimals" % mark)

    # content habits
    if fmt != "free":
        if not sec.get("overall_soundscape", "").strip():
            res.warnings.append("overall_soundscape is empty: H3 does not do silence well, describe the ambience")
        if "non_diegetic_music" in sec and not sec["non_diegetic_music"].strip():
            res.warnings.append("non_diegetic_music is empty: write N/A when there is no score")
    negs = [m.group(0) for m in _RX_NEG.finditer(re.sub(r"<d>.*?</d>", " ", body, flags=re.S))]     # what somebody says is not a description
    if negs:
        res.warnings.append("negations tend to backfire (%s): describe what is there instead" % ", ".join(sorted(set(n.lower() for n in negs))[:4]))
    if fmt == "ref":
        words = len(re.findall(r"\w+", re.sub(r"<[^>]+>", " ", sec.get("detailed_description", ""))))
        res.info.append("detailed_description: %d words (the guide suggests 350-500 for generation)" % words)
    if len(prompt) > MAX_PROMPT_CHARS:
        res.info.append("%d characters; the hosted API caps prompts at %d" % (len(prompt), MAX_PROMPT_CHARS))
    return res
