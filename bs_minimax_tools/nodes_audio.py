# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Drama 3 Script and ACE Music Song: the text those two audio models read, built from menus so nobody has to remember the tags.

Both nodes only write text. Drama 3 Script goes into the text of Drama 3 Generate; ACE Music Song gives the caption, the lyrics, the
plan and the duration that ComfyUI's ACE Music Flash nodes ask for. A menu sets how many lines or sections the node shows, which only
exists in ComfyUI's node API, so this module needs ComfyUI to define the nodes; the writing lives in audio_prompts.py and needs nothing.
"""
from __future__ import annotations

from . import audio_prompts as A

try:  # a menu that changes the node's fields comes from ComfyUI's node API
    from comfy_api.latest import io
except Exception:  # pragma: no cover - outside ComfyUI (the pack's own tests)
    io = None

CATEGORY = "Bone-Studio/Audio/Prompt"
MAX_LINES = 8
MAX_SECTIONS = 10
NO_LYRICS = "none: instrumental"
# The fields of a line and of a section carry their number in their name: the name is what the node shows beside each one.
LINE, LINE_SPEAKER, LINE_DELIVERY, LINE_OWN, LINE_SOUND = "line %d", "line %d: speaker", "line %d: delivery", "line %d: delivery in your own words", "line %d: sound before it"
SECTION, SECTION_NOTES, SECTION_WORDS = "section %d", "section %d: arrangement", "section %d: words"

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}


def lines_of(choice):
    """The lines out of what the 'lines' menu hands over: a dict with the count under 'lines' and each line's fields numbered."""
    values = dict(choice) if isinstance(choice, dict) else {"lines": choice}
    count = int(str(values.get("lines") or 1))
    return [dict(text=values.get(LINE % n, ""), speaker=values.get(LINE_SPEAKER % n, 0),
                 delivery=values.get(LINE_DELIVERY % n, A.D3_DELIVERY_NAMES[0]), own_delivery=values.get(LINE_OWN % n, ""),
                 sound=values.get(LINE_SOUND % n, "none")) for n in range(1, count + 1)]


def sections_of(choice):
    """The sections out of what the 'sections' menu hands over."""
    values = dict(choice) if isinstance(choice, dict) else {"sections": choice}
    count = str(values.get("sections") or NO_LYRICS)
    count = int(count) if count.isdigit() else 0
    return [dict(section=values.get(SECTION % n, A.ACE_SECTIONS[0]), arrangement=values.get(SECTION_NOTES % n, ""),
                 words=values.get(SECTION_WORDS % n, "")) for n in range(1, count + 1)]


if io is not None and hasattr(io, "DynamicCombo"):

    def _line(n):
        return [
            io.Int.Input(LINE_SPEAKER % n, default=0, min=0, max=A.MAX_SPEAKER,
                         tooltip="Who says this line. Speaker 0 uses the voice wired to voice0 of Drama 3 Generate, speaker 1 uses voice1."),
            io.Combo.Input(LINE_DELIVERY % n, options=list(A.D3_DELIVERY_NAMES),
                           default=A.D3_DELIVERY_NAMES[0],
                           tooltip="How the whole line is played. The node writes it in square brackets before the line."),
            io.String.Input(LINE_OWN % n, default="",
                            placeholder=A.D3_OWN_EXAMPLE,
                            tooltip="Optional. Any short direction in plain words; it takes the place of the menu above."),
            io.Combo.Input(LINE_SOUND % n, options=list(A.D3_SOUNDS), default="none",
                           tooltip="A sound or a silence before the line. Inside the line, type it where it happens: Well [sighs] fine."),
            io.String.Input(LINE % n, default="", multiline=True, placeholder=A.D3_LINE_EXAMPLE,
                            tooltip=A.D3_CHEATSHEET),
        ]

    def _section(n):
        return [
            io.Combo.Input(SECTION % n, options=list(A.ACE_SECTIONS),
                           default=A.ACE_SECTIONS[min(n, len(A.ACE_SECTIONS)) - 1],
                           tooltip="The tag that opens this part of the song. The node writes it in square brackets."),
            io.String.Input(SECTION_NOTES % n, default="",
                            placeholder=A.ACE_ARRANGEMENT_EXAMPLE,
                            tooltip="Optional. What plays in this section; it is written inside the tag, after a dash."),
            io.String.Input(SECTION_WORDS % n, default="", multiline=True,
                            placeholder=A.ACE_WORDS_EXAMPLE, tooltip=A.ACE_CHEATSHEET),
        ]

    class BSAudioDrama3Script(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(
                node_id="BSAudioDrama3Script",
                display_name="BS Drama 3 Script",
                category=CATEGORY,
                description=("The text for Fish Audio Drama 3, written with its direction tags. Choose how many lines, and for each one who "
                             "speaks, how it is played and the sound before it; the node adds the tags and shows the finished script.\n\n"
                             + A.D3_CHEATSHEET),
                search_aliases=["fish audio", "fish speech", "drama 3", "tts", "voice", "dialogue", "emotion", "tags", "speaker", "whisper"],
                is_output_node=True,
                inputs=[
                    io.DynamicCombo.Input("lines", tooltip="How many lines the script has. Each line gets its own speaker, delivery and sound.",
                                          options=[io.DynamicCombo.Option(str(count), [field for n in range(1, count + 1) for field in _line(n)])
                                                   for count in range(1, MAX_LINES + 1)]),
                    io.Combo.Input("language", options=list(A.D3_LANGUAGES), default=A.D3_LANGUAGES[0],
                                   tooltip="Optional hint of the main language, written after each line and never spoken. Each line is "
                                           "still spoken in the language it is written in."),
                ],
                outputs=[io.String.Output(display_name="text"), io.String.Output(display_name="check")],
            )

        @classmethod
        def execute(cls, lines, language=A.D3_LANGUAGES[0]) -> io.NodeOutput:
            text, check = A.d3_script(lines_of(lines), language)
            return io.NodeOutput(text, check, ui={"text": [check, text]})

    class BSAudioAceMusicSong(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(
                node_id="BSAudioAceMusicSong",
                display_name="BS ACE Music Song",
                category=CATEGORY,
                description=("A song for ACE Music V1 Flash: the description, the lyrics with their section tags, and the plan that fixes "
                             "tempo, key, metre and language. Fill in the sound, choose how many sections and write the words under each.\n\n"
                             + A.ACE_CHEATSHEET),
                search_aliases=["ace music", "ace step", "music", "song", "lyrics", "caption", "bpm", "key", "chorus", "verse", "instrumental"],
                is_output_node=True,
                inputs=[
                    io.String.Input("style", display_name="genre and style", default="", multiline=True, placeholder=A.ACE_STYLE_EXAMPLE,
                                    tooltip="What kind of music, as specific as you can. This weighs most."),
                    io.Combo.Input("voice", options=list(A.ACE_VOICES), default=A.ACE_VOICES[0],
                                   tooltip="Who sings. 'instrumental, no voice' gives a track without words whatever the sections say."),
                    io.String.Input("own_voice", display_name="voice in your own words", default="", placeholder="hoarse male voice, close and low",
                                    tooltip="Optional. Gender, register and manner in plain words; it takes the place of the menu above."),
                    io.String.Input("instruments", default="", placeholder=A.ACE_INSTRUMENTS_EXAMPLE,
                                    tooltip="The instruments that carry the song."),
                    io.String.Input("mood", default="", placeholder=A.ACE_MOOD_EXAMPLE, tooltip="Mood and energy."),
                    io.String.Input("production", default="", placeholder=A.ACE_PRODUCTION_EXAMPLE,
                                    tooltip="How it is recorded and mixed."),
                    io.Float.Input("seconds", default=60.0, min=5.0, max=A.ACE_MAX_SECONDS, step=1.0,
                                   tooltip="The longest the song may run, up to 600 s. The model may end a little earlier."),
                    io.Int.Input("bpm", display_name="tempo (BPM)", default=0, min=0, max=300,
                                 tooltip="0 leaves the tempo to the model. Any other value is written into the plan, which fixes it."),
                    io.Combo.Input("key", options=list(A.ACE_KEYS), default=A.ACE_KEYS[0], tooltip="The key, fixed in the plan."),
                    io.Combo.Input("metre", options=list(A.ACE_METRES), default=A.ACE_METRES[0], tooltip="Beats per bar, fixed in the plan."),
                    io.Combo.Input("language", options=list(A.ACE_LANGUAGES), default=A.ACE_LANGUAGES[0],
                                   tooltip="The language of the voice. With tempo, key or metre fixed, choose it too: a plan without a "
                                           "language is sung as English."),
                    io.DynamicCombo.Input("sections", tooltip="How many sections the lyrics have. A section without words is an instrumental passage.",
                                          options=[io.DynamicCombo.Option(NO_LYRICS, [])] +
                                                  [io.DynamicCombo.Option(str(count), [field for n in range(1, count + 1) for field in _section(n)])
                                                   for count in range(1, MAX_SECTIONS + 1)]),
                ],
                outputs=[io.String.Output(display_name="caption"), io.String.Output(display_name="lyrics"), io.String.Output(display_name="plan"),
                         io.Float.Output(display_name="duration"), io.String.Output(display_name="check")],
            )

        @classmethod
        def execute(cls, sections, style="", voice=A.ACE_VOICES[0], own_voice="", instruments="", mood="", production="", seconds=60.0, bpm=0,
                    key=A.ACE_KEYS[0], metre=A.ACE_METRES[0], language=A.ACE_LANGUAGES[0]) -> io.NodeOutput:
            caption, lyrics, plan, duration, check = A.ace_song(style, voice, own_voice, instruments, mood, production, seconds, bpm, key, metre,
                                                                language, sections_of(sections))
            return io.NodeOutput(caption, lyrics, plan, duration, check, ui={"text": [check, caption, lyrics, plan]})

    NODE_CLASS_MAPPINGS = {"BSAudioDrama3Script": BSAudioDrama3Script, "BSAudioAceMusicSong": BSAudioAceMusicSong}
    NODE_DISPLAY_NAME_MAPPINGS = {"BSAudioDrama3Script": "BS Drama 3 Script", "BSAudioAceMusicSong": "BS ACE Music Song"}
