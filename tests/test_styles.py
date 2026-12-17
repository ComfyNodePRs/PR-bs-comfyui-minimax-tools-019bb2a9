# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Style presets of the H3-Image prompt nodes: the look goes last, in the style slot when the task has one."""
import pytest

from bs_minimax_tools import h3i_styles as S
from bs_minimax_tools import h3i_tasks as IT
from bs_minimax_tools import nodes_image as NI
from bs_minimax_tools import task_fields as F

NOIR = "1950s colour film noir (Technicolor)"


def test_none_leaves_every_task_as_it_was():
    for task in F.IMAGE_TASKS:
        before = IT.build_image_task(task, IT.ImageTaskContext())
        after = F.image_task_from_menu({"task": task})
        assert (after.brief, after.instruction) == (before.brief, before.instruction), task


@pytest.mark.parametrize("task", F.IMAGE_TASKS)
def test_every_task_takes_the_style_and_still_passes_the_check(task):
    r = F.image_task_from_menu({"task": task}, NOIR, "rain on the windows")
    assert "three-strip Technicolor" in r.brief and "rain on the windows" in r.brief
    assert "three-strip Technicolor" in r.instruction
    assert NI._check(r.brief, len(r.pictures), r.family).startswith("OK"), task


def test_a_task_with_its_own_style_slot_uses_it_instead_of_its_default():
    r = F.image_task_from_menu({"task": "text to image"}, NOIR)
    assert "35mm colour photograph" not in r.brief and "The whole target image" not in r.brief
    assert "A frame from a 1950s colour film noir" in r.brief


def test_edits_end_with_the_look_of_the_whole_target_image():
    r = F.image_task_from_menu({"task": "replace object"}, "1950s black-and-white film noir")
    assert r.brief.endswith(".") and "The whole target image looks like a frame from a 1950s black-and-white film noir" in r.brief


def test_notes_alone_work_and_unknown_presets_are_named():
    assert S.look(S.NONE, "  colours slightly faded. ") == "colours slightly faded"
    with pytest.raises(ValueError, match="unknown style preset"):
        S.look("nope")


def test_caption_and_edit_brief_nodes_take_the_style():
    caption = NI.BSH3ImageCaption().build("a man in a hat", "", "", "", "", "", "", "", True, NOIR)[0]
    assert "three-strip Technicolor" in caption
    assert "style_preset" in NI.BSH3ImageEditBrief.INPUT_TYPES()["optional"]
    assert "style_preset" in NI.BSH3ImageLLMBrief.INPUT_TYPES()["optional"]
    system, user = NI.BSH3ImageLLMBrief().brief("text to image", "a man in a hat", "", "", "", NOIR)
    assert "three-strip Technicolor" in user
