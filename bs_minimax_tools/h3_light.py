# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""A light prompt: plain text in, the layout MiniMax H3 expects out.

You write what is seen and heard, the way you would tell it. This module turns it into the official layout:

  several shots     a line that starts with the second of the cut opens a shot:  '3.5: a close-up of her hands'
  spoken lines      'The baker says: "Good morning."'  becomes  The baker (S1) says: <d>[English] Good morning.</d>
  no references     the three fields (integrated_multimodal_description, overall_soundscape, non_diegetic_music)
  with references   the six sections, with subject_definitions and retention_analysis written from the references

A text that is already in sections is passed through untouched. Pure Python: no torch, no ComfyUI.
"""
from __future__ import annotations

import copy
import re

from . import h3_grammar as G
from . import h3_grid as grid

START_FROM = ("text only", "first frame", "first and last frame", "last frame")
_MODE = {"text only": "t2va", "first frame": "i2va", "first and last frame": "fl2va", "last frame": "l2va"}

SHOTS_HELP = ("Several shots in one text: start a line with the second of the cut, '3.5: a close-up of her hands'. "
              "A line that starts with 'a' or 'an' gets 'the camera cuts to' in front; any other line is kept as written.")
DIALOGUE_HELP = ("A spoken line: write it in quotes after the verb, 'The baker says: \"Good morning.\"'. It is tagged for you. "
                 "For another language write 'says in Spanish: \"...\"' or set the language in the advanced settings.")
PROMPT_HELP = "What is seen and heard, in order: the framing, who is there, what they do, how the camera moves. " + SHOTS_HELP + " " + DIALOGUE_HELP

_CUT_LINE = re.compile(r"^\s*(?:(\d+):)?(\d+(?:\.\d+)?)\s*s?\s*:\s+(\S.*)$")
_MARKED = re.compile(r"^\s*\[Shot 1\]\s*", re.I)
_SPEECH = re.compile(r"\b(says|say|asks|ask|replies|reply|answers|answer|shouts|shout|whispers|whisper|murmurs|murmur|adds|add|calls out|sings|sing)\b"
                     r"([^\"“”<.!?\n]{0,80}?)\s*[:,]?\s*[\"“]([^\"”\n]+)[\"”][.,]?")
_WRITTEN = re.compile(r"\b(sign|signs|poster|label|banner|screen|headline|title|caption|logo|neon|board|letters|lettering|text|note|page|plate)\b", re.I)
_PRONOUN = re.compile(r"^(?:then |and then |and )?(he|she|they|it)$", re.I)
_SENTENCE_START = re.compile(r"(?:^|(?<=[.!?;])\s+|(?<=[.!?][\"”])\s+|\n)")
_JOINED = re.compile(r"(?:^|\s)(?:and then|and|then)$", re.I)
_EXTRA_LINE = re.compile(r"^\s*(sound|sounds|soundscape|music|style)\s*:\s*(\S.*)$", re.I)
SOUND_DEFAULT = "Natural ambient sound consistent with the scene."
EXTRAS_HELP = "A line that starts with 'sound:', 'music:' or 'style:' sets that part of the prompt."


def _says_it(who: str) -> str:
    """The words that name what speaks, out of everything written before the verb.

    'A man stops, reads the sign on the door and' -> 'A man stops' (the verb shares the subject of the sentence);
    'The sign on the door' -> itself."""
    tail = re.split(r"[,;]", who)[-1].strip()
    if _JOINED.search(tail):
        return " ".join(who.split()[:3])
    return tail


def split_extras(text: str):
    """(text without them, {'sound': ..., 'music': ..., 'style': ...}) from lines such as 'sound: rain on the roof'."""
    kept, extras = [], {}
    for line in str(text or "").splitlines():
        found = _EXTRA_LINE.match(line)
        if found:
            key = found.group(1).lower()
            extras["sound" if key.startswith("sound") else key] = found.group(2).strip()
        else:
            kept.append(line)
    return "\n".join(kept), extras


def mode_key(start_from: str) -> str:
    """'first frame' -> 'i2va'. The older names ('i2va (first frame)') are understood too."""
    text = str(start_from).strip().lower()
    if text in _MODE:
        return _MODE[text]
    head = text.split(" ", 1)[0]
    if head in _MODE.values():
        return head
    raise ValueError("unknown start: %r. Use one of: %s." % (start_from, ", ".join(START_FROM)))


def _sentence(text: str) -> str:
    text = G._one_line(text)
    if not text or text[-1] in ".!?" or text.endswith("</d>") or text.endswith('."') or text.endswith('.”'):
        return text
    return text + "."


def is_sectioned(text: str) -> bool:
    """True when the text already is a finished H3 prompt (three fields or six sections)."""
    return G.detect_format(str(text or "")) != "free"


# ───────────────────────────────────────────────────────────── shots
def shots_from_text(description):
    """The shots written in one description: a line that starts with a time ('3.5:', '3.5s:', '00:03.5:') opens a new shot at that second."""
    text = str(description or "")
    if _MARKED.match(text):                       # already marked '[Shot 1] ... [Shot 2] At ...': one body, kept as written
        return [G.Shot(G._one_line(_MARKED.sub("", text, count=1)))]
    shots, current = [], []

    def close():
        if not current:
            return
        time, phrase, parts = current[0], current[1], current[2:]
        shots.append(G.Shot(_sentence(" ".join(parts)), time, phrase))

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        found = _CUT_LINE.match(line)
        if found:
            close()
            body = found.group(3).strip()
            seconds = int(found.group(1) or 0) * 60 + float(found.group(2))
            current = [seconds, "the camera cuts to" if body.lower().startswith(("a ", "an ")) else "", body]
        elif current:
            current.append(line)
        else:
            current = [None, "", line]
    close()
    if shots and shots[0].cut_time is not None:
        raise ValueError("the first lines of the description are the first shot, which has no cut time: write it before the line that starts with '%g:'"
                         % shots[0].cut_time)
    return shots


# ───────────────────────────────────────────────────────────── spoken lines
def tag_dialogue(text: str, language: str = "English"):
    """'The baker says: "Good morning."' -> 'The baker (S1) says: <d>[English] Good morning.</d>'.  Returns (text, notes).

    Only a quote that follows a verb of speech is a spoken line; a sign that 'says "OPEN"' and any other quoted text stay as written.
    Each new speaker takes the next id; 'she' or 'he' keeps the id of the last speaker. Text that already has <d> tags is left alone."""
    text = str(text or "")
    if "<d>" in text or not _SPEECH.search(text):
        return text, []
    speakers, pronouns, notes, out, last = {}, {}, [], [], 0

    def new_id():
        return len(set(speakers.values()) | set(pronouns.values())) + 1

    for found in _SPEECH.finditer(text):
        before = text[last:found.start()]
        starts = [m.end() for m in _SENTENCE_START.finditer(text, 0, found.start())]
        who = G._one_line(text[max(last, starts[-1] if starts else 0):found.start()]).strip(" ,;:")
        if not who or _WRITTEN.search(_says_it(who)):
            continue
        tagged = re.search(r"\(S(\d+)\)\s*$", who)
        pronoun = _PRONOUN.match(who)
        if tagged:
            sid = int(tagged.group(1))
        elif pronoun:
            word = pronoun.group(1).lower()
            if word not in pronouns:                  # 'she' after one named speaker is that speaker; otherwise somebody new
                named = sorted(set(speakers.values()) - set(pronouns.values()))
                pronouns[word] = named[0] if len(named) == 1 and not pronouns else new_id()
            sid = pronouns[word]
        else:
            key = re.sub(r"^(?:then |and then |and )", "", who.lower())
            if key not in speakers:
                speakers[key] = new_id()
            sid = speakers[key]
        gap = found.group(2)
        lang = next((name for name in G.LANGUAGES if re.search(r"\bin %s\b" % name, gap, re.I)), language)
        gap = re.sub(r"\s*\bin %s\b" % re.escape(lang), "", gap, flags=re.I)        # it is in the tag now
        words = found.group(3).strip()
        if words[-1:] not in ".!?…":
            words += "."
        out.append(before.rstrip() + ("" if tagged else " (S%d)" % sid) + " " + found.group(1) + gap.rstrip() + ": <d>[%s] %s</d>" % (lang, words))
        notes.append("spoken line tagged (S%d) [%s]: %s" % (sid, lang, words if len(words) < 60 else words[:57] + "..."))
        last = found.end()
    if not notes:
        return text, []
    return "".join(out) + text[last:], notes


# ───────────────────────────────────────────────────────────── the prompt
def _first_sentences(text: str, count: int = 2) -> str:
    """The summary of a light prompt: its first sentences, without what is said (the action that leads to a line is kept)."""
    plain = []
    for part in re.split(r"(?<=[.!?])\s+(?![^<]*</d>)|(?<=</d>)\s*", G._one_line(text)):
        if not part:
            continue
        spoken = re.search(r"\(S\d+\)", part)
        if spoken or "<d>" in part:
            lead = re.sub(r"[\s,;]*(?:\b(?:and then|and|then))?\s*$", "", part[:spoken.start()] if spoken else part.split("<d>")[0], flags=re.I)
            if len(lead.split()) < 6:               # 'She (S1) says: ...' leaves nothing worth a sentence
                continue
            part = lead.rstrip(" ,;:") + "."
        plain.append(part)
    return " ".join(plain[:count]).strip()


def auto_subjects(specs):
    """Every appearance or object picture stands for a subject, even when nobody numbered it: the first free numbers, in label order."""
    specs = [copy.copy(s) for s in specs]
    taken = {s.subject for s in specs if s.subject and s.kind == "image"}
    free = (n for n in range(1, 10) if n not in taken)
    for spec in specs:
        if spec.kind == "image" and not spec.subject and spec.role in ("appearance", "object"):
            spec.subject = next(free, 0)
    return specs


def light_prompt(text, sound="", style="", music="N/A", start_from="text only", frames=124, specs=None, language="English",
                 summary="", task_types=None, extra_definitions="", extra_retention=""):
    """(prompt, check text, ok) from plain text. With `specs` (the declared references) the result is a six-section reference prompt."""
    frames = grid.align_frame_count(frames)
    seconds = frames / grid.FPS
    specs = list(specs or [])
    pictures, videos, audios = G.label_counts(specs) if specs else (None, None, None)
    notes = []
    if not G._one_line(text):
        raise ValueError("the prompt is empty: write what is seen and heard")
    if is_sectioned(text):
        prompt, shots = str(text).strip(), []
        notes.append("the text is already a finished prompt: used as written")
    else:
        text, extras = split_extras(text)
        sound = sound if G._one_line(sound) else extras.get("sound", "")
        style = style if G._one_line(style) else extras.get("style", "")
        music = extras.get("music", music) if G._one_line(music) in ("", "N/A") else music
        for key in sorted(extras):
            notes.append("%s taken from its line: %s" % (key, extras[key] if len(extras[key]) < 60 else extras[key][:57] + "..."))
        if not G._one_line(text):
            raise ValueError("the prompt is empty: write what is seen and heard")
        sound = sound if G._one_line(sound) else SOUND_DEFAULT
        body, spoken = tag_dialogue(text, language)
        notes += spoken
        shots = shots_from_text(body)
        if specs:
            subjects = sorted({s.subject for s in specs if s.subject})
            if subjects and not re.search(r"<(?:Subject|Picture|Video|Audio) \d+>", body):
                notes.append("warning: the text names no reference. Write %s where the referenced %s."
                             % (" / ".join("<Subject %d>" % n for n in subjects), "subject appears" if len(subjects) == 1 else "subjects appear"))
            prompt = G.build_reference_prompt(specs, summary or _first_sentences(shots[0].body), shots, sound, music, style,
                                              task_types, extra_definitions, extra_retention)
        else:
            prompt = G.build_base_prompt(mode_key(start_from), shots, sound, music, style, grid.duration_text(frames))
    lint = G.lint_prompt(prompt, seconds, pictures, videos, audios)
    lint.warnings += G.check_shot_times(shots, seconds)
    check = "\n".join([lint.text()] + notes)
    return prompt, check, lint.ok
