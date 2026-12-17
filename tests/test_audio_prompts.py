# SPDX-License-Identifier: GPL-3.0-only
"""The scripts for Fish Audio Drama 3 and the songs for ACE Music V1 Flash that the two audio prompt nodes write."""
import re

from bs_minimax_tools import audio_prompts as A
from bs_minimax_tools import nodes_audio as N


def test_drama3_line_orders_speaker_delivery_sound_words_and_hint():
    line = A.d3_line("Es el momento.  No hagas preguntas.", speaker=1, delivery="frightened", sound="breathes in", language="es · Spanish")
    assert line == "<|speaker:1|> [frightened, short of breath] [breathes in] Es el momento. No hagas preguntas. [language: es]"


def test_drama3_plain_line_carries_no_direction():
    assert A.d3_line("Ready?") == "<|speaker:0|> Ready?"
    assert A.d3_line("   ") == ""


def test_drama3_own_words_replace_the_menu_and_lose_their_brackets():
    line = A.d3_line("Fine.", delivery="excited", own_delivery="[icy calm, as if you already accepted it.]")
    assert line == "<|speaker:0|> [icy calm, as if you already accepted it] Fine."
    assert A.d3_line("Fine.", delivery=A.OWN_WORDS) == "<|speaker:0|> Fine."


def test_drama3_every_ready_made_delivery_is_one_short_control():
    for name, words in A.D3_DELIVERIES.items():
        if words:
            assert "[" not in words and "]" not in words and "\n" not in words and len(words) < 60, name
    assert A.D3_DELIVERY_NAMES[0].startswith("plain") and A.D3_DELIVERY_NAMES[-1] == A.OWN_WORDS
    assert A.D3_SOUNDS[0] == "none" and {"sighs", "laughs", "pause", "gasps", "clears throat", "hesitates"} <= set(A.D3_SOUNDS)


def test_drama3_script_skips_empty_lines_and_names_the_voices_to_wire():
    script, check = A.d3_script([dict(text="Ready?", speaker=0), dict(text=""), dict(text="Always.", speaker=1, delivery="amused")])
    assert script == "<|speaker:0|> Ready?\n<|speaker:1|> [amused, holding back a smile] Always."
    assert check.startswith("2 lines") and "voice0, voice1" in check and "\n" not in check


def test_drama3_spoken_words_leave_every_control_out():
    line = "<|speaker:0|> [with cold, contained anger] Well [sighs] fine, <whisper>you win</whisper>. [language: en]"
    assert A.d3_spoken(line) == "Well fine, you win ."


def test_drama3_check_flags_what_the_model_would_misread():
    assert "left open" in A.d3_check("<|speaker:0|> [sighs Fine.")
    assert "inside another" in A.d3_check("<|speaker:0|> [sad [very]] Fine.")
    assert "closing tag" in A.d3_check("<|speaker:0|> Promise me <whisper>you won't tell.")
    assert "read aloud" in A.d3_check("<|speaker:0|> (whispering) Fine.")
    assert "no words" in A.d3_check("<|speaker:0|> [sighs]")
    assert "0 to 15" in A.d3_check("<|speaker:16|> Hello.")
    assert A.d3_check("").startswith("Nothing to say")


def test_drama3_node_reads_its_lines_out_of_the_menu():
    choice = {"lines": "2", "line 1: speaker": 0, "line 1: delivery": "urgent", "line 1: delivery in your own words": "", "line 1: sound before it": "none",
              "line 1": "Es el momento.", "line 2: speaker": 1, "line 2: delivery": A.D3_DELIVERY_NAMES[0], "line 2: delivery in your own words": "",
              "line 2: sound before it": "pause", "line 2": "¿Ahora?", "line 3": "left over from a longer script"}
    script, _ = A.d3_script(N.lines_of(choice), "es · Spanish")
    assert script == ("<|speaker:0|> [urgent, low voice, in a hurry] Es el momento. [language: es]\n"
                      "<|speaker:1|> [pause] ¿Ahora? [language: es]")
    assert len(N.lines_of("3")) == 3


def test_ace_caption_keeps_the_order_that_weighs_most():
    caption = A.ace_caption("Slow noir bolero.", "warm male baritone", "", "nylon guitar, upright bass,", "melancholic", "warm tape", 84)
    assert caption == "Slow noir bolero, warm male baritone, nylon guitar, upright bass, melancholic, warm tape, 84 BPM"
    assert A.ace_caption("Jazz trio", A.ACE_INSTRUMENTAL) == "Jazz trio, instrumental"
    assert A.ace_caption("Jazz trio", "soft female vocal", "hoarse male voice") == "Jazz trio, hoarse male voice"


def test_ace_section_writes_the_tag_with_its_notes_and_strips_the_lines():
    block, lines = A.ace_section("Verse 1", "Male Lead, Tight Bass", "  Suena el teléfono a las tres  \n\n y nadie quiere contestar ")
    assert block == "[Verse 1 - Male Lead, Tight Bass]\nSuena el teléfono a las tres\ny nadie quiere contestar" and lines == 2
    assert A.ace_section("Guitar Solo", "Twangy Telecaster Lick") == ("[Guitar Solo - Twangy Telecaster Lick]", 0)
    assert A.ace_section("[Outro]") == ("[Outro]", 0)


def test_ace_plan_holds_only_what_is_fixed():
    assert A.ace_plan() == "" and A.ace_plan(0, A.ACE_KEYS[0], A.ACE_METRES[0], A.ACE_LANGUAGES[0]) == ""
    assert A.ace_plan(84, "D minor", "4 beats per bar", "es · Spanish") == "bpm: 84\nkeyscale: D minor\nlanguage: es\ntimesignature: 4"
    assert all(re.fullmatch(r"[A-G][♭#]? (major|minor)", key) for key in A.ACE_KEYS[1:]) and len(A.ACE_KEYS) == 25


def test_ace_song_with_words():
    sections = [dict(section="Verse 1", arrangement="", words="Suena el teléfono a las tres\ny nadie quiere contestar"),
                dict(section="Instrumental Break", arrangement="Muted Trumpet", words=""),
                dict(section="Chorus", arrangement="", words="Es el momento")]
    caption, lyrics, plan, duration, check = A.ace_song("Slow noir bolero", "smoky male vocal", seconds=60, bpm=84, key="D minor",
                                                        metre="4 beats per bar", language="es · Spanish", sections=sections)
    assert caption == "Slow noir bolero, smoky male vocal, 84 BPM"
    assert lyrics == ("[Verse 1]\nSuena el teléfono a las tres\ny nadie quiere contestar\n\n[Instrumental Break - Muted Trumpet]\n\n"
                      "[Chorus]\nEs el momento")
    assert plan == "bpm: 84\nkeyscale: D minor\nlanguage: es\ntimesignature: 4" and duration == 60.0
    assert check.startswith("3 sung lines in 3 sections, up to 60 s.") and "\n" not in check


def test_ace_song_without_words_is_an_instrumental_with_no_language():
    caption, lyrics, plan, duration, check = A.ace_song("Noir jazz cue", instruments="muted trumpet", seconds=1000, bpm=96,
                                                        language="es · Spanish", sections=[dict(section="Intro", arrangement="Solo Bass", words="")])
    assert caption == "Noir jazz cue, instrumental, muted trumpet, 96 BPM" and lyrics == "[Intro - Solo Bass]"
    assert plan == "bpm: 96" and duration == A.ACE_MAX_SECONDS and check.startswith("Instrumental")
    caption, lyrics, plan, _, _ = A.ace_song("Noir jazz cue", A.ACE_INSTRUMENTAL, sections=[dict(section="Hook", arrangement="", words="la la")])
    assert caption.endswith("instrumental") and lyrics == "[Hook]" and plan == ""


def test_ace_check_warns_about_a_plan_without_language_and_about_too_many_words():
    words = "\n".join("line %d" % n for n in range(30))
    _, _, _, _, check = A.ace_song("Pop", "soft female vocal", seconds=30, bpm=120, sections=[dict(section="Verse 1", arrangement="", words=words)])
    assert "choose the language too" in check and "is tight" in check
    _, _, _, _, check = A.ace_song("", sections=[dict(section="Verse 1", arrangement="", words="x" * 5000)])
    assert "description is empty" in check and "Shorten the lyrics" in check


def test_ace_node_reads_its_sections_out_of_the_menu():
    assert N.sections_of(N.NO_LYRICS) == [] and N.sections_of({"sections": N.NO_LYRICS, "section 1: words": "left over"}) == []
    got = N.sections_of({"sections": "2", "section 1": "Verse 1", "section 1: arrangement": "", "section 1: words": "uno", "section 2": "Chorus",
                         "section 2: words": "dos"})
    assert got == [dict(section="Verse 1", arrangement="", words="uno"), dict(section="Chorus", arrangement="", words="dos")]


def test_cheatsheets_name_every_form_of_control():
    for piece in ("[sighs]", "<whisper>", "<slow>", "<emphasis>", "<|speaker:0|>", "[language: es]", "parentheses"):
        assert piece in A.D3_CHEATSHEET, piece
    for piece in ("[Chorus - Full Band, Bright Guitars]", "(oh yeah)", "4,096", "600 s", "instrumental"):
        assert piece in A.ACE_CHEATSHEET, piece
