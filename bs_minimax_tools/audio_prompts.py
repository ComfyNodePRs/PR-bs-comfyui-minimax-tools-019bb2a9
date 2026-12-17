# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""The words two audio models read, written for you: a script for Fish Audio Drama 3 and a song for ACE Music V1 Flash.

Drama 3 is directed inside its text: a speaker tag opens each line, a few words in square brackets set how the line is played, a sound
in square brackets happens where it is written, and a pair of angle-bracket tags shapes only the words between them. ACE Music reads a
description of the sound, lyrics grouped under section tags, and a short plan that fixes tempo, key, metre and language. Nothing here
needs ComfyUI: the nodes in nodes_audio.py only put these functions behind menus.
"""
from __future__ import annotations

import re

# ───────────────────────────────────────────────────────────── Fish Audio Drama 3
MAX_SPEAKER = 15
OWN_WORDS = "your own words"

# What the menu says -> the direction written before the line. Directions are free natural language: these are only ready-made ones.
D3_DELIVERIES = {
    "plain, as the voice clip": "",
    "excited": "with bright eager excitement",
    "happy": "warm and happy, smiling",
    "amused": "amused, holding back a smile",
    "laughing": "laughing",
    "tender": "tender and close, almost a murmur",
    "sad": "with heavy, deflated sadness",
    "tired": "tired, worn out, almost giving up",
    "nervous": "nervous, hesitant",
    "frightened": "frightened, short of breath",
    "urgent": "urgent, low voice, in a hurry",
    "surprised": "surprised, caught off guard",
    "angry, contained": "with cold, contained anger",
    "angry, shouting": "furious, almost shouting",
    "firm": "firm and commanding",
    "icy calm": "icy calm, as if you already accepted it",
    "whispering": "whispering",
    OWN_WORDS: None,
}
D3_DELIVERY_NAMES = tuple(D3_DELIVERIES)

# A sound or a silence that happens before the line. Inside the line they are typed where they happen: Well [sighs] fine.
D3_SOUNDS = ("none", "pause", "long pause", "sighs", "breathes in", "gasps", "laughs", "chuckles", "scoffs", "sobs", "clears throat",
             "hesitates")

# The hint names the main language of the request and is never spoken. Each line is still spoken in the language it is written in.
D3_LANGUAGES = ("no hint", "es · Spanish", "en · English", "fr · French", "de · German",
                "it · Italian", "pt · Portuguese", "nl · Dutch", "pl · Polish", "ru · Russian", "tr · Turkish", "ar · Arabic",
                "hi · Hindi", "ja · Japanese", "ko · Korean", "zh · Chinese")

D3_LINE_EXAMPLE = ("Well [sighs] fine, you win.\nPromise me <whisper>you won't tell her</whisper>.\n"
                   "Sounds go in [ ] where they happen: [laughs] [pause] [gasps]")
D3_OWN_EXAMPLE = "icy calm, as if you already accepted it"

D3_CHEATSHEET = (
    "How Drama 3 is directed, all of it inside the text:\n"
    "• Delivery of a whole line: a few words in square brackets before it. [with heavy, deflated sadness] We didn't make it.\n"
    "• A sound or a silence where it happens: Well [sighs] fine, you win. [laughs]   Others: [pause] [gasps] [clears throat] [hesitates]\n"
    "• Only some words: Promise me <whisper>you won't tell her</whisper>.   Also <slow>...</slow> and <emphasis>...</emphasis>\n"
    "• Who speaks: <|speaker:0|> to <|speaker:15|> opens a line; speaker N uses the voice wired to voiceN.\n"
    "• Language hint, never spoken: [language: es] after the line.\n"
    "Every direction is free natural language, so any wording works. Keep each one short, on one line, with no brackets inside "
    "brackets. Text in round parentheses is read aloud. The voice clip sets the base: a flat clip gives flatter takes.")

_CONTROL = re.compile(r"\[[^\[\]\n]*\]|<\|[^|<>\n]*\|>|</?[A-Za-z][A-Za-z ]*>")
_OPEN = re.compile(r"<([A-Za-z][A-Za-z ]*)>")
_CLOSE = re.compile(r"</([A-Za-z][A-Za-z ]*)>")


def d3_language_code(choice):
    """'es' out of 'es · Spanish'; '' for no hint. A bare code typed by hand is kept."""
    code = str(choice or "").split("·")[0].strip().lower()
    return "" if not code or code.startswith("no") else code


def d3_line(text, speaker=0, delivery="plain, as the voice clip", own_delivery="", sound="none", language=""):
    """One line of the script: <|speaker:N|> [delivery] [sound] text [language: xx]. An empty text gives an empty line."""
    words = " ".join(str(text or "").split())
    if not words:
        return ""
    own = str(own_delivery or "").strip().strip("[]").strip().rstrip(".")
    direction = own or (D3_DELIVERIES.get(delivery) or "")
    parts = ["<|speaker:%d|>" % max(0, min(MAX_SPEAKER, int(speaker)))]
    if direction:
        parts.append("[%s]" % direction)
    if sound and sound != "none":
        parts.append("[%s]" % sound)
    parts.append(words)
    code = d3_language_code(language)
    if code:
        parts.append("[language: %s]" % code)
    return " ".join(parts)


def d3_spoken(line):
    """The words of a line that are read aloud: the line without its controls."""
    return " ".join(_CONTROL.sub(" ", line).split())


def d3_script(lines, language=""):
    """(script, check) from a list of lines, each a dict with text, speaker, delivery, own_delivery and sound."""
    script = [d3_line(language=language, **line) for line in lines]
    script = [line for line in script if line]
    return "\n".join(script), d3_check("\n".join(script))


def d3_check(script):
    """What a reader should know before running the script: who speaks, how long it roughly is, and anything the model would misread."""
    lines = [line for line in str(script or "").split("\n") if line.strip()]
    if not lines:
        return "Nothing to say yet: write the first line."
    notes, speakers, seconds = [], [], 0.0
    for number, line in enumerate(lines, 1):
        where = "Line %d" % number
        for found in re.findall(r"<\|speaker:([0-9]+)\|>", line):
            if int(found) > MAX_SPEAKER:
                notes.append("%s: speakers go from 0 to %d." % (where, MAX_SPEAKER))
            elif int(found) not in speakers:
                speakers.append(int(found))
        bare = _CONTROL.sub(" ", line)
        if "[" in bare or "]" in bare:
            notes.append("%s: a square bracket is left open or sits inside another one. A direction is one short [ ... ] with no brackets inside." % where)
        opened, closed = _OPEN.findall(line), _CLOSE.findall(line)
        if sorted(opened) != sorted(closed):
            notes.append("%s: <%s> needs its closing tag on the same line, as in <whisper>...</whisper>." % (where, (opened or closed)[0]))
        if "(" in bare:
            notes.append("%s: text in round parentheses is read aloud. A direction goes in [ ]." % where)
        spoken = d3_spoken(line)
        if not spoken:
            notes.append("%s has no words to say." % where)
        seconds += len(spoken) / 15.0 + 0.8 * len(re.findall(r"\[(?:long )?pause\]", line))
    if not speakers:
        speakers = [0]
    who = ", ".join("voice%d" % n for n in sorted(speakers))
    head = "%d line%s, about %d s of speech. Voice%s to wire: %s." % (len(lines), "" if len(lines) == 1 else "s", max(1, round(seconds)),
                                                                     "" if len(speakers) == 1 else "s", who)
    return "\n".join([head] + notes)


# ───────────────────────────────────────────────────────────── ACE Music V1 Flash
ACE_LIMIT = 4096  # description and lyrics together, with their headings
ACE_MAX_SECONDS = 600.0
ACE_INSTRUMENTAL = "instrumental, no voice"

ACE_VOICES = (OWN_WORDS, ACE_INSTRUMENTAL, "soft female vocal", "bright female vocal", "breathy whispered female vocal",
              "female expressive vocal", "warm male baritone", "smoky male vocal", "male tenor, belted chorus", "gentle male vocal",
              "male and female duet", "gospel choir backing", "children's choir")

# The section tags the model's own guide names, plus the three its examples use most on top of them.
ACE_SECTIONS = ("Intro", "Verse 1", "Verse 2", "Verse 3", "Pre-Chorus", "Chorus", "Post-Chorus", "Bridge", "Breakdown",
                "Instrumental Break", "Guitar Solo", "Interlude", "Hook", "Final Chorus", "Outro")

ACE_KEYS = ("left to the model",) + tuple("%s %s" % (note, mode) for mode, notes in (
    ("major", ("C", "D♭", "D", "E♭", "E", "F", "F#", "G", "A♭", "A", "B♭", "B")),
    ("minor", ("C", "C#", "D", "E♭", "E", "F", "F#", "G", "G#", "A", "B♭", "B"))) for note in notes)
ACE_METRES = ("left to the model", "4 beats per bar", "3 beats per bar", "6 beats per bar")
ACE_LANGUAGES = ("detected from the lyrics", "es · Spanish", "en · English", "fr · French", "de · German", "pt · Portuguese",
                 "ja · Japanese", "ko · Korean", "zh · Chinese", "ru · Russian")

ACE_STYLE_EXAMPLE = "Slow noir bolero, 1950s ballroom"
ACE_INSTRUMENTS_EXAMPLE = "nylon guitar, upright bass, brushed drums, muted trumpet"
ACE_MOOD_EXAMPLE = "melancholic, intimate, late at night"
ACE_PRODUCTION_EXAMPLE = "vintage studio recording, warm tape, a little room reverb"
ACE_ARRANGEMENT_EXAMPLE = "Male Lead, Tight Bass, Piano Comping"
ACE_WORDS_EXAMPLE = "One sung phrase per line.\nBacking voices in parentheses: (oh yeah)\nEmpty = an instrumental passage"

ACE_CHEATSHEET = (
    "How ACE Music reads a song:\n"
    "• Description: the sound, most telling first. Genre and style, the voice, the instruments that carry the song, mood, production, "
    "tempo. Describe the sound rather than naming an artist. English is the safest language for it.\n"
    "• Lyrics: sections that open with a tag in square brackets, one sung phrase per line, in the language of the song. A tag can carry "
    "arrangement notes after a dash: [Chorus - Full Band, Bright Guitars]. A section with no lines is an instrumental passage. Backing "
    "voices and ad-libs go in parentheses: (oh yeah). The model sings what is written: write the chorus again where it returns.\n"
    "• No lyrics at all gives an instrumental.\n"
    "• Words in the description only suggest tempo, key and metre. The plan fixes them, and the language with them.\n"
    "Description and lyrics together hold 4,096 characters; a song runs up to 600 s. Each seed is another song for the same words.")


def _code(choice):
    code = str(choice or "").split("·")[0].strip().lower()
    return "" if not code or " " in code else code


def ace_caption(style="", voice=OWN_WORDS, own_voice="", instruments="", mood="", production="", bpm=0, instrumental=False):
    """The description: genre and style, voice, instruments, mood, production, tempo, in the order that weighs most."""
    sung = str(own_voice or "").strip() or ("" if voice in (OWN_WORDS, ACE_INSTRUMENTAL) else str(voice or ""))
    if instrumental or voice == ACE_INSTRUMENTAL:
        sung = "instrumental"
    parts = [str(part or "").strip().strip(",").rstrip(".").strip() for part in (style, sung, instruments, mood, production)]
    if int(bpm or 0) > 0:
        parts.append("%d BPM" % int(bpm))
    return ", ".join(part for part in parts if part)


def ace_section(section, arrangement="", words=""):
    """One section of the lyrics: its tag, with the arrangement notes after a dash, and its lines stripped."""
    name = str(section or "").strip().strip("[]").strip() or "Verse"
    notes = str(arrangement or "").strip().strip("[]").strip().lstrip("-").strip()
    tag = "[%s - %s]" % (name, notes) if notes else "[%s]" % name
    lines = [line.strip() for line in str(words or "").split("\n") if line.strip()]
    return "\n".join([tag] + lines), len(lines)


def ace_lyrics(sections):
    """(lyrics, sung lines) from a list of dicts with section, arrangement and words."""
    blocks, sung = [], 0
    for section in sections:
        block, lines = ace_section(**section)
        blocks.append(block)
        sung += lines
    return "\n\n".join(blocks), sung


def ace_plan(bpm=0, key="", metre="", language=""):
    """The lines of the plan that are fixed, in the plan's own YAML; empty when nothing is fixed and the model writes all of it."""
    lines = []
    if int(bpm or 0) > 0:
        lines.append("bpm: %d" % int(bpm))
    if key and not str(key).startswith("left"):
        lines.append("keyscale: %s" % key)
    code = _code(language)
    if code:
        lines.append("language: %s" % code)
    beats = str(metre or "").split(" ")[0]
    if beats.isdigit():
        lines.append("timesignature: %s" % beats)
    return "\n".join(lines)


def ace_song(style="", voice=OWN_WORDS, own_voice="", instruments="", mood="", production="", seconds=60.0, bpm=0, key="", metre="",
             language="", sections=()):
    """(caption, lyrics, plan, duration, check) of a song."""
    lyrics, sung = ace_lyrics(list(sections))
    instrumental = sung == 0 or voice == ACE_INSTRUMENTAL
    if voice == ACE_INSTRUMENTAL:
        lyrics, sung = "\n\n".join(ace_section(s.get("section"), s.get("arrangement", ""))[0] for s in sections), 0
    caption = ace_caption(style, voice, own_voice, instruments, mood, production, bpm, instrumental)
    plan = ace_plan(bpm, key, metre, "" if instrumental else language)
    duration = max(5.0, min(ACE_MAX_SECONDS, float(seconds or 60.0)))
    notes = []
    if not caption:
        notes.append("The description is empty: say at least the genre and style.")
    used = len("# Caption\n%s\n\n# Lyric\n%s" % (caption, lyrics))
    if used > ACE_LIMIT:
        notes.append("Description and lyrics take %d characters; the model reads %d. Shorten the lyrics." % (used, ACE_LIMIT))
    if plan and not instrumental and "language:" not in plan:
        notes.append("Tempo, key or metre are fixed, so the plan is yours: choose the language too, or the words are sung as English.")
    if sung and duration / sung < 2.5:
        notes.append("%d sung lines in %d s is tight: lines that do not fit are rushed or left out." % (sung, round(duration)))
    kind = "Instrumental" if instrumental else "%d sung line%s in %d section%s" % (sung, "" if sung == 1 else "s", len(sections),
                                                                                  "" if len(sections) == 1 else "s")
    fixed = ", ".join(plan.split("\n")) if plan else "nothing: the model plans tempo, key, metre and language"
    head = "%s, up to %d s. %d of %d characters. Fixed in the plan: %s." % (kind, round(duration), used, ACE_LIMIT, fixed)
    return caption, lyrics, plan, duration, "\n".join([head] + notes)
