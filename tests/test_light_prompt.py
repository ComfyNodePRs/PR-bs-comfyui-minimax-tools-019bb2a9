# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""The light prompt: plain text in, the official layout out (H3 Prompt, and the prompt typed on H3 Reference Encode)."""
import pytest

from bs_minimax_tools import h3_grammar as G
from bs_minimax_tools import h3_light as L
from bs_minimax_tools import nodes_prompt, nodes_refs
from test_nodes import img

S = G.RefSpec


# ----------------------------------------------------------------------------- the three fields
def test_plain_text_becomes_the_three_fields():
    prompt, check, ok = L.light_prompt("A dog runs along the beach", "Waves and gulls.", "Live-action", frames=124)
    assert prompt == ("integrated_multimodal_description: [Shot 1] Live-action, a dog runs along the beach.\n"
                      "overall_soundscape: Waves and gulls.\nnon_diegetic_music: N/A")
    assert ok and check.startswith("OK")


def test_an_empty_sound_gets_the_default_line_and_an_empty_text_is_refused():
    prompt, _, _ = L.light_prompt("A dog runs.")
    assert "overall_soundscape: Natural ambient sound consistent with the scene." in prompt      # a default that also fits outdoors
    with pytest.raises(ValueError, match="the prompt is empty"):
        L.light_prompt("  \n ")


@pytest.mark.parametrize("start, line", [
    ("text only", ""),
    ("first frame", "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."),
    ("first and last frame", "Picture 2 (from Shot 1) aligns with the 5.17-second mark of the target video."),
    ("last frame", "<Picture 1> (from [Shot 1]) aligns with the 5.17-second mark of the target video."),
])
def test_start_from_sets_the_first_line(start, line):
    prompt, _, ok = L.light_prompt("A dog runs.", "Wind.", start_from=start, frames=124)
    assert ok
    assert prompt.startswith("integrated_multimodal_description:") if not line else line in prompt.split("\n")[0]


def test_the_older_mode_names_are_understood():
    assert [L.mode_key(m) for m in ("t2va (text only)", "i2va (first frame)", "fl2va (first + last frame)", "l2va (last frame)")] == ["t2va", "i2va", "fl2va", "l2va"]
    assert [L.mode_key(m) for m in L.START_FROM] == ["t2va", "i2va", "fl2va", "l2va"]
    with pytest.raises(ValueError, match="unknown start"):
        L.mode_key("sideways")


def test_several_shots_are_lines_that_start_with_a_time():
    text = "A wide shot of the harbour at dawn.\n3.5: a close-up of his hands on the rope\n00:07: The view switches to the empty quay."
    prompt, check, ok = L.light_prompt(text, "Waves.", frames=245)
    assert "[Shot 2] At 00:03.500, the camera cuts to a close-up of his hands on the rope." in prompt
    assert "[Shot 3] At 00:07.000, the view switches to the empty quay." in prompt and ok
    late, check, _ = L.light_prompt("A wide shot.\n9: a close-up", "Waves.", frames=124)
    assert "past the clip" in check


# ----------------------------------------------------------------------------- spoken lines
def test_a_quote_after_a_verb_of_speech_is_tagged():
    text, notes = L.tag_dialogue('A woman stops at the window. She says: "Qué frío hace hoy". The sign above the door says "LIBROS". '
                                 'A man behind her asks in Spanish, "¿Entramos?"')
    assert text == ('A woman stops at the window. She (S1) says: <d>[English] Qué frío hace hoy.</d> The sign above the door says "LIBROS". '
                    'A man behind her (S2) asks: <d>[Spanish] ¿Entramos?</d>')              # the language named in the text is in the tag now
    assert len(notes) == 2


def test_speakers_keep_their_number():
    text, _ = L.tag_dialogue('The baker with a calm voice says: "Good morning." She adds: "Fresh bread today."')
    assert text.count("(S1)") == 2 and "(S2)" not in text
    text, _ = L.tag_dialogue('He whispers: "Run." Then she replies, "No". They shout "Go"; she adds quietly "please"')
    assert text == ("He (S1) whispers: <d>[English] Run.</d> Then she (S2) replies: <d>[English] No.</d> They (S3) shout: <d>[English] Go.</d>; "
                    "she (S2) adds quietly: <d>[English] please.</d>")


def test_text_without_speech_and_text_already_tagged_stay_as_written():
    for text in ('The poster reads "SALE" and nobody speaks.', "He (S1) says: <d>[English] Hi.</d>", 'A neon sign says "OPEN" above the door.'):
        assert L.tag_dialogue(text) == (text, [])


def test_the_language_setting_tags_the_lines():
    prompt, check, ok = L.light_prompt('The baker says: "Buenos días."', "A quiet shop.", language="Spanish")
    assert "The baker (S1) says: <d>[Spanish] Buenos días.</d>" in prompt and ok
    assert "spoken line tagged (S1) [Spanish]" in check


# ----------------------------------------------------------------------------- with references: the six sections
def test_with_references_the_six_sections_are_written():
    specs = L.auto_subjects([S("image", "appearance"), S("audio", "voice timbre", subject=1)])
    prompt, check, ok = L.light_prompt('<Subject 1> walks along a wet street, stops and turns her head. She says: "Good morning."', specs=specs)
    assert ok, check
    sections = G.split_sections(prompt)
    assert [k for k in sections if k in G.REF_FIELDS] == list(G.REF_FIELDS)
    assert sections["subject_definitions"].startswith("<Subject 1> is the subject depicted in <Picture 1>.")
    assert "<Audio 1> is the voice-timbre reference for <Subject 1> (S1)." in sections["subject_definitions"]
    assert sections["summary"] == "[reference generation + audio reference] <Subject 1> walks along a wet street, stops and turns her head."
    assert "She (S1) says: <d>[English] Good morning.</d>" in sections["detailed_description"]


def test_pictures_nobody_numbered_become_subjects_without_touching_the_references():
    given = [S("image", "appearance"), S("image", "environment"), S("image", "object", subject=1), S("image", "appearance")]
    numbered = L.auto_subjects(given)
    assert [s.subject for s in numbered] == [2, 0, 1, 3]
    assert [s.subject for s in given] == [0, 0, 1, 0]


def test_a_text_that_names_no_reference_is_warned():
    _, check, ok = L.light_prompt("The woman walks.", specs=L.auto_subjects([S("image", "appearance")]))
    assert ok and "warning: the text names no reference. Write <Subject 1> where the referenced subject appears." in check


def test_a_finished_prompt_passes_through_unchanged():
    base = "integrated_multimodal_description: [Shot 1] A dog runs.\noverall_soundscape: Wind.\nnon_diegetic_music: N/A"
    prompt, check, ok = L.light_prompt(base, "ignored", "ignored")
    assert prompt == base and ok and "used as written" in check
    assert L.is_sectioned(base) and not L.is_sectioned("A dog runs.")


# ----------------------------------------------------------------------------- the nodes
def test_h3_prompt_node_matches_the_older_base_prompt_word_for_word():
    text = "A woman in a yellow raincoat stands at a tram stop.\n3.5: a close-up of her suitcase"
    for old, new in zip(("t2va (text only)", "i2va (first frame)", "fl2va (first + last frame)", "l2va (last frame)"), L.START_FROM):
        before = nodes_prompt.BSH3BasePrompt().build(old, 245, "Live-action, cinematic", text, "Rain.", "N/A")
        after = nodes_prompt.BSH3Prompt().build(text, "Rain.", "Live-action, cinematic", new, 245)
        assert after[0] == before[0], new
        assert after[1].startswith("OK")


def test_h3_prompt_node_with_references_matches_the_older_reference_prompt():
    from test_nodes import chain
    refs, _ = chain()
    summary = "Replace the man with <Subject 1>, who moves like <Video 2>."
    text = "The same shot with <Subject 1> (S1), the sailor from <Picture 1> and <Picture 2>, moving as in <Video 2> and speaking in the voice of <Audio 2>."
    before = nodes_prompt.BSH3ReferencePrompt().build(refs, 124, summary, "", text, "The original track <Audio 1>.", "N/A", "auto")
    after = nodes_prompt.BSH3Prompt().build(text, "The original track <Audio 1>.", "", "text only", 124, summary=summary, refs=refs)
    assert after[0] == before[0]


def test_h3_prompt_node_is_the_only_prompt_writer_in_the_menus():
    assert not getattr(nodes_prompt.BSH3Prompt, "DEPRECATED", False)
    for name in ("BSH3Shot", "BSH3DialogueLine", "BSH3BasePrompt", "BSH3ReferencePrompt"):
        assert nodes_prompt.NODE_CLASS_MAPPINGS[name].DEPRECATED is True, name
    spec = nodes_prompt.BSH3Prompt.INPUT_TYPES()
    assert list(spec["required"])[:5] == ["prompt", "sound", "style", "start_from", "length"]
    assert list(spec["optional"]) == ["refs"]
    assert spec["required"]["prompt"][1]["placeholder"] and spec["required"]["sound"][1]["placeholder"]


class _Core:
    calls = []

    @classmethod
    def execute(cls, clip, prompt, width, height, length, ref_image_size, vae, audio_vae, **refs):
        cls.calls.append(prompt)
        return ("COND", {"samples": "LATENT"})


def test_a_prompt_typed_on_reference_encode_is_laid_out_from_the_references(monkeypatch):
    monkeypatch.setattr(nodes_refs, "_core_reference_node", lambda: _Core)
    _Core.calls.clear()
    refs, _ = nodes_refs.BSH3Reference().add("auto", 0, "", "auto", "", "reuse 1:1 (fully_copy)", image=img())
    out = nodes_refs.BSH3ReferenceEncode().encode("CLIP", "<Subject 1> walks along a wet street.", 1344, 768, 124, "match", True, refs=refs)
    sent = _Core.calls[0]
    assert [k for k in G.split_sections(sent) if k in G.REF_FIELDS] == list(G.REF_FIELDS)
    assert "<Subject 1> is the subject depicted in <Picture 1>." in sent and "[Shot 1] <Subject 1> walks along a wet street." in sent
    assert out[3].startswith("OK") and "prompt sent to the model:" in out[3] and sent in out[3]
    assert refs[0]["spec"].subject == 0, "the references themselves are not renumbered"


def test_a_finished_prompt_on_reference_encode_goes_through_as_written(monkeypatch):
    monkeypatch.setattr(nodes_refs, "_core_reference_node", lambda: _Core)
    _Core.calls.clear()
    refs, _ = nodes_refs.BSH3Reference().add("auto", 1, "the sailor", "auto", "", "reuse 1:1 (fully_copy)", image=img())
    finished = nodes_prompt.BSH3Prompt().build("<Subject 1> walks.", "Wind.", "", "text only", 124, refs=refs)[0]
    out = nodes_refs.BSH3ReferenceEncode().encode("CLIP", finished, 1344, 768, 124, "match", True, refs=refs)
    assert _Core.calls == [finished] and "prompt sent to the model" not in out[3]


def test_the_typed_prompt_sits_after_the_older_settings():
    """A workflow saved when the prompt was a socket keeps its values by position: the new text box has to come last."""
    from bs_minimax_tools import nodes_image
    for cls, before in ((nodes_refs.BSH3ReferenceEncode, ["width", "height", "length", "ref_image_size", "strict"]),
                        (nodes_image.BSH3ImageEncode, ["family", "width", "height", "strict", "backend", "weight_strength", "empty_image_until"]),
                        (nodes_prompt.BSH3PromptLint, ["length", "pictures", "videos", "audios", "strict"]),
                        (nodes_image.BSH3ImagePromptLint, ["pictures", "family", "width", "height"])):
        required = cls.INPUT_TYPES()["required"]
        widgets = [k for k, v in required.items() if k != "clip"]
        assert widgets == before + ["prompt"], cls.__name__
        assert required["prompt"][1].get("multiline") and not required["prompt"][1].get("forceInput")


def test_a_speaker_who_read_a_sign_still_speaks():
    """Only what a written thing 'says' stays in quotes: a person who looked at a sign earlier in the sentence is still a speaker."""
    text, notes = L.tag_dialogue('<Subject 1> stops at the window, reads the sign on the door and says in Spanish: "Está cerrada."')
    assert text.endswith("the sign on the door and (S1) says: <d>[Spanish] Está cerrada.</d>") and len(notes) == 1
    text, notes = L.tag_dialogue('A woman holds a poster and shouts: "Now!"')
    assert "(S1) shouts: <d>[English] Now!</d>" in text
    for written in ('The sign on the door says "CLOSED".', 'The neon sign flickers and says "OPEN".', 'A man waits. The poster behind him says: "WANTED".'):
        assert L.tag_dialogue(written) == (written, []), written


def test_the_language_named_in_the_text_moves_into_the_tag():
    text, _ = L.tag_dialogue('The fisherman says in Spanish: "Hoy no salimos."')
    assert text == "The fisherman (S1) says: <d>[Spanish] Hoy no salimos.</d>"
    text, _ = L.tag_dialogue('The fisherman says quietly in French: "Pas aujourd\'hui."')
    assert text == "The fisherman (S1) says quietly: <d>[French] Pas aujourd'hui.</d>"


def test_sound_music_and_style_can_be_lines_of_the_text():
    """One box is enough: the node that only has the prompt box (H3 Reference Encode) takes the sound from a line."""
    typed = "A wide shot of a harbour at dawn, a fisherman coils a rope.\nsound: water against the hulls, gulls\nmusic: a slow cello\nstyle: Live-action, cinematic"
    prompt, check, ok = L.light_prompt(typed)
    assert ok and "overall_soundscape: water against the hulls, gulls" in prompt and "non_diegetic_music: a slow cello" in prompt
    assert "[Shot 1] Live-action, cinematic, a wide shot of a harbour" in prompt and "sound:" not in prompt.split("overall_soundscape")[0]
    assert "sound taken from its line" in check
    # the node's own boxes win over a line
    prompt, _, _ = L.light_prompt(typed, sound="Only wind.", style="Anime")
    assert "overall_soundscape: Only wind." in prompt and "[Shot 1] Anime, a wide shot" in prompt
    with pytest.raises(ValueError):
        L.light_prompt("sound: rain")


def test_spoken_words_are_not_read_as_a_description():
    prompt, check, ok = L.light_prompt('A fisherman looks at the clouds and says in Spanish: "Hoy no salimos. Viene temporal."')
    assert ok and "negations" not in check and "<d>[Spanish] Hoy no salimos. Viene temporal.</d>" in prompt


def test_the_summary_keeps_the_action_and_leaves_out_what_is_said():
    specs = [S("image", "appearance", subject=1, subject_desc="a woman around forty")]
    typed = ('<Subject 1> walks along a wet street, stops in front of a bookshop window and says in Spanish: "Está cerrada. Vuelvo mañana." '
             'The camera tracks beside her.')
    prompt, _, ok = L.light_prompt(typed, specs=specs)
    summary = G.split_sections(prompt)["summary"]
    assert ok and "<Subject 1> walks along a wet street, stops in front of a bookshop window. The camera tracks beside her." in summary
    assert "<d>" not in summary and "(S1)" not in summary and "Vuelvo" not in summary
    # a sentence that is only somebody speaking leaves nothing behind
    prompt, _, _ = L.light_prompt('<Subject 1> sits by the fire in a dark room. She says: "Come in."', specs=specs)
    assert G.split_sections(prompt)["summary"].endswith("<Subject 1> sits by the fire in a dark room.")
