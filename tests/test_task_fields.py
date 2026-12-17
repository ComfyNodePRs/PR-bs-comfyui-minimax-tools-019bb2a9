# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""The task prompts show, for each task, only the blanks that task reads, under the name they have in it."""
import pytest

from bs_minimax_tools import h3_tasks as T
from bs_minimax_tools import h3i_tasks as IT
from bs_minimax_tools import nodes_image, nodes_prompt
from bs_minimax_tools import task_fields as F

# Two blanks fill the same place in these tasks; the node shows one.
SAME_PLACE = {"motion transfer": {"target"}, "performance reference": {"target"}, "exact voice (audio reuse)": {"target"},
              "voice timbre (audio reference)": {"target"}}
IMAGE_SAME_PLACE = {"restyle": {"style"}}


def test_every_task_has_its_fields():
    assert tuple(F.VIDEO) == tuple(T.PRESET_NAMES) and tuple(F.IMAGE) == tuple(IT.PRESET_NAMES)
    for table in (F.VIDEO, F.IMAGE):
        for task, fields in table.items():
            labels = [f.label for f in fields]
            assert fields and len(set(labels)) == len(labels), task
            for f in fields:
                assert f.kind in ("line", "text", "toggle", "language"), (task, f.label)
                assert f.label == f.label.strip() and "." not in f.label and f.label != "task", (task, f.label)
                assert f.kind != "toggle" or f.attr in ("source_has_audio", "use_image"), (task, f.label)
                assert f.kind != "language" or f.attr == "language", (task, f.label)
                assert f.tooltip, (task, f.label)
            assert not all(f.advanced for f in fields), task


@pytest.mark.parametrize("task", T.PRESET_NAMES)
def test_a_video_task_shows_exactly_the_blanks_it_reads(task):
    base = F.video_task(task, 124, dialogue="Hello.")
    reads = set()
    for attr in ("subject", "target", "detail", "dialogue", "voice", "source_has_audio", "use_image", "language"):
        other = {"source_has_audio": False, "use_image": False, "language": "Spanish"}.get(attr, "ZZZ")
        if F.video_task(task, 124, **{"dialogue": "Hello.", attr: other})[:2] != base[:2]:
            reads.add(attr)
    assert reads - SAME_PLACE.get(task, set()) == {f.attr for f in F.VIDEO[task]}


@pytest.mark.parametrize("task", IT.PRESET_NAMES)
def test_an_image_task_shows_exactly_the_blanks_it_reads(task):
    def brief(**blanks):
        kw = dict(subject="", target="", detail="", style="", texts="", aspect="")
        kw.update(blanks)
        return IT.build_image_task(task, IT.ImageTaskContext(**kw)).brief

    reads = {attr for attr in ("subject", "target", "detail", "style", "texts")
             if brief(**{attr: "ZZZ | a | b | c" if attr == "texts" else "ZZZ"}) != brief()}
    assert reads - IMAGE_SAME_PLACE.get(task, set()) == {f.attr for f in F.IMAGE[task]}


def test_the_grey_example_is_what_the_task_writes_for_an_empty_blank():
    """The example of a field is taken from the task itself: with the blank empty, those words are in the prompt."""
    missing = []
    for task, fields in F.VIDEO.items():
        prompt = F.video_task(task, 124)[0]
        missing += [(task, f.label) for f in fields if f.kind in ("line", "text") and f.attr not in ("dialogue", "voice") and f.example
                    and f.example.lower() not in prompt.lower()]
    for task, fields in F.IMAGE.items():
        result = F.image_task_from_menu({"task": task})
        text = (result.brief + "\n" + result.instruction).lower()
        missing += [(task, f.label) for f in fields if f.kind in ("line", "text") and f.example and f.example.lower() not in text]
    assert not missing, missing


def test_the_menu_hands_over_its_fields_by_name():
    choice = {"task": "character swap", "who is replaced": "the man in the grey coat", "the new character": "a robot", "the source video has sound": False}
    new = F.video_task_from_menu(choice, 124, style="Live-action")
    old = nodes_prompt.BSH3TaskPrompt().build("character swap", 124, "the man in the grey coat", "a robot", "", "", "", "English", "", "Live-action", "", "N/A", False, True)
    assert new == old
    assert "the man in the grey coat in it is the performer to replace" in new[0] and "<Audio 1>" not in new[0]
    # a name the task does not have is ignored; a missing one takes its default
    assert F.video_task_from_menu({"task": "restyle", "who is replaced": "x"}, 124) == F.video_task("restyle", 124)
    assert F.video_task_from_menu("restyle", 124) == F.video_task("restyle", 124)
    with pytest.raises(ValueError, match="unknown task"):
        F.video_task_from_menu({"task": "paint the fence"}, 124)


# The prompt nodes of the example workflows, as they were before the task menu: the new node has to write the same prompts.
FACE = ("face refine (crop, mask, reference)",
        dict(subject="a woman in her forties with short silver hair", target="walks along a street and turns her head from a three-quarter view to a profile",
             detail="natural skin texture with fine pores and faint lines at the corners of the eyes", scene="", dialogue="", language="English", voice="",
             style="Live-action, cinematic, soft overcast daylight, crisp focus on the face", soundscape="", music="N/A", source_has_audio=True, use_image=True),
        {"who it is": "a woman in her forties with short silver hair", "what the head does": "walks along a street and turns her head from a three-quarter view to a profile",
         "skin and hair detail": "natural skin texture with fine pores and faint lines at the corners of the eyes", "an identity picture is connected": True})
ZONE = ("zone refine (crop, mask)",
        dict(subject="the front of a red tram", target="comes closer along a wet street at blue hour", detail="the driver is clearly seen behind the windscreen",
             scene="", dialogue="", language="English", voice="", style="Live-action, cinematic, crisp focus", soundscape="", music="N/A", source_has_audio=True, use_image=False),
        {"what the zone shows": "the front of a red tram", "what it does": "comes closer along a wet street at blue hour",
         "the detail to bring out": "the driver is clearly seen behind the windscreen", "a reference picture is connected": False})
CHARACTER = ("consistent character",
             dict(subject="a woman in her forties", target="walks along a wet cobbled street", detail="", scene="A medium tracking shot. <Subject 1>, a woman in her forties, walks.",
                  dialogue="", language="English", voice="", style="Live-action, cinematic", soundscape="Footsteps on wet cobblestones.", music="N/A",
                  source_has_audio=False, use_image=True),
             {"who it is": "a woman in her forties", "what they do": "walks along a wet cobbled street"})


@pytest.mark.parametrize("task, old, new", [FACE, ZONE, CHARACTER])
def test_the_task_menu_writes_the_same_prompt_as_the_older_node(task, old, new):
    before = nodes_prompt.BSH3TaskPrompt().build(task, 124, **old)
    after = F.video_task_from_menu({"task": task, **new}, 124, old["scene"], old["style"], old["soundscape"], old["music"])
    assert after == before


@pytest.mark.parametrize("task, old, new", [
    ("replace object", ("the yellow taxi", "a red vintage delivery van with plain side panels", "parked in the same spot, seen in side profile"),
     {"what is replaced": "the yellow taxi", "what replaces it": "a red vintage delivery van with plain side panels", "how it sits": "parked in the same spot, seen in side profile"}),
    ("outfit / try-on", ("the woman", "the camel wool coat", "worn open over her boiler suit"),
     {"who wears it": "the woman", "the garment": "the camel wool coat", "how it is worn": "worn open over her boiler suit"}),
    ("relight / time of day", ("the street", "blue hour just after sunset", "the bookshop window glows warm from inside"),
     {"the new light": "blue hour just after sunset", "how it falls": "the bookshop window glows warm from inside"}),
])
def test_the_image_task_menu_writes_the_same_prompt_as_the_older_node(task, old, new):
    before = nodes_image.BSH3ImageTaskPrompt().build(task, "brief", old[0], old[1], old[2], "", "", "")
    result = F.image_task_from_menu({"task": task, **new})
    assert (result.brief, result.wiring_text(), result.instruction) == (before[0], before[1], before[4])


# ───────────────────────────────────────────────────────────── references shown on the node, and the help pages
@pytest.mark.parametrize("table,tasks", [(F.VIDEO, F.VIDEO_TASKS), (F.IMAGE, F.IMAGE_TASKS)])
def test_every_task_says_its_references_and_has_help(table, tasks):
    for task in tasks:
        refs = F.task_references(table, task)
        assert refs.startswith("References:"), task
        assert F.task_help(table, task).startswith("### Task: %s" % task)
        for f in F.fields(table, task):
            ref = F.field_ref(table, task, f)
            if ref.startswith(("picture_", "video_", "audio_")):
                assert ref in refs, (task, f.label, ref)       # a field never points at a reference the task does not take
                assert F.field_display_name(table, task, f).endswith(ref)


def test_field_refs_name_real_fields():
    for kind, table in (("video", F.VIDEO), ("image", F.IMAGE)):
        for task, refs in F.FIELD_REFS[kind].items():
            labels = {f.label for f in F.fields(table, task)}
            assert set(refs) <= labels, (task, set(refs) - labels)


def test_character_in_a_photographed_place_names_both_pictures():
    refs = F.task_references(F.IMAGE, "character in a photographed place")
    assert "picture_1 = <Picture 1>: the character reference  <- 'who it is'" in refs
    assert "picture_2 = <Picture 2>: the photo of the place  <- 'the place'" in refs


def test_every_node_has_a_help_page():
    import os
    from bs_minimax_tools import nodes as N
    docs = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web", "docs")
    names = set(N.NODE_CLASS_MAPPINGS) | {"BSH3MultiReference", "BSH3ImageMultiReference", "BSH3Task", "BSH3ImageTask",
                                          "BSAudioDrama3Script", "BSAudioAceMusicSong"}
    pages = {f[:-3] for f in os.listdir(docs) if f.endswith(".md")}
    assert names <= pages, names - pages
    for name in pages:
        text = open(os.path.join(docs, name + ".md"), encoding="utf-8").read()
        assert text.startswith("# ") and "## How to use" in text, name
