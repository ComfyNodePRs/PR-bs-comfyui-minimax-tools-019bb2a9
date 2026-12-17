# SPDX-License-Identifier: GPL-3.0-only
"""H3-Image helpers that need no torch: the canvas grid, the prompt grammar and the task presets."""
import pytest

from bs_minimax_tools import h3i_grammar as G
from bs_minimax_tools import h3i_grid as IG
from bs_minimax_tools import h3i_tasks as T


# ----------------------------------------------------------------------------- grid
@pytest.mark.parametrize("aspect, mp, size", [
    ("16:9", 16, (5472, 3072)),
    ("16:9", 4, (2720, 1536)),
    ("9:16", 16, (3072, 5472)),
    ("1:1", 32, (5792, 5792)),
])
def test_size_for_is_on_the_grid_and_near_the_target(aspect, mp, size):
    assert IG.size_for(aspect, mp) == size
    assert size[0] % 32 == 0 and size[1] % 32 == 0
    assert abs(IG.megapixels(*size) - mp) / mp < 0.03


def test_parse_aspect_forms():
    assert IG.parse_aspect("16x9") == (16.0, 9.0)
    assert IG.parse_aspect("16/9") == (16.0, 9.0)
    assert IG.parse_aspect("1.5") == (1.5, 1.0)
    assert IG.parse_aspect((3, 2)) == (3.0, 2.0)
    with pytest.raises(ValueError):
        IG.parse_aspect("wide")


def test_fit_to_megapixels_keeps_the_shape_and_can_refuse_to_upscale():
    assert IG.fit_to_megapixels(2720, 1536, 16) == (5440, 3072)
    assert IG.fit_to_megapixels(1000, 700, 16, allow_upscale=False) == (992, 704)
    assert IG.closest_aspect(5440, 3072) == "16:9"
    assert IG.reduced_ratio(5472, 3072) == "57:32"


def test_reference_sizes_follow_the_core_node():
    # The text encoder looks at 1024 px on the short edge; the VAE copy is clamped to 1024..2048.
    assert IG.ref_vision_size(2720, 1536) == (1824, 1024)
    assert IG.ref_vae_size(2720, 1536) == (2720, 1536)
    assert IG.ref_vae_size(5440, 3072) == (3616, 2048)
    assert IG.ref_vae_size(800, 600) == (1376, 1024)
    assert IG.light_reference_size(2720, 1536) == (1824, 1024)


def test_default_canvas():
    assert IG.default_canvas(None) == (2048, 2048)
    assert IG.default_canvas((2720, 1536)) == (2720, 1536)
    assert IG.default_canvas(None, "p-h3-image") == (2912, 2912)


def test_plan_native_size_and_warnings():
    p = IG.plan("h3-image", "16:9", 0)
    assert (p.width, p.height) == (5472, 3072) and not p.warnings
    assert "6 steps" in p.text() and "32 MP" in p.text()
    assert IG.plan("h3-image", "1:1", 32).warnings == []          # studio-verified ceiling
    assert any("below" in w for w in IG.plan("h3-image", "16:9", 4).warnings)      # 4 MP is too small for this model
    assert IG.plan("h3-image", "16:9", 8).warnings == []
    assert "ClownsharKSampler" in p.text() and "never reuse the seed" in p.text()
    assert any("above" in w for w in IG.plan("h3-image", "1:1", 40).warnings)
    custom = IG.plan("h3-image", "1:1", 0, 1000, 1000)
    assert (custom.width, custom.height) == (992, 992)
    assert any("rounded" in w for w in custom.warnings)


def test_budget_counts_reference_tokens():
    b = IG.budget((5440, 3072), [(5440, 3072), (1760, 2368)])
    assert b.canvas_tokens == 16320
    assert [r[3] for r in b.refs] == [7232, 4070]
    assert b.total_tokens == 16320 + 7232 + 4070
    assert "<Picture 2>" in b.text()


def test_region_stays_inside_and_shares_the_working_shape():
    r = IG.region_for((1000, 600, 400, 300), (5440, 3072), 1.25, None, megapixel_target=4.0)
    assert 0 <= r.x and r.x + r.w <= 5440 and 0 <= r.y and r.y + r.h <= 3072
    assert r.x <= 1000 and r.x + r.w >= 1400 and r.y <= 600 and r.y + r.h >= 900
    assert r.work_w % 32 == 0 and r.work_h % 32 == 0
    assert abs(r.work_w / r.work_h - r.w / r.h) < 0.01
    edge = IG.region_for((5300, 2900, 400, 400), (5440, 3072), 1.5)
    assert edge.x + edge.w <= 5440 and edge.y + edge.h <= 3072


def test_grid_cells_read_left_to_right_top_to_bottom():
    cells = IG.grid_cells((2048, 2048), 2, 2, 0.01)
    assert len(cells) == 4
    assert cells[0][:2] == (10, 10) and cells[1][0] > cells[0][0] and cells[2][1] > cells[0][1]
    assert len({c[2:] for c in cells}) == 1


# ----------------------------------------------------------------------------- grammar
def refs_woman_coat():
    return G.assign([G.ImageRef("edit base", "the woman"), G.ImageRef("garment", "the camel coat")])


def test_assign_numbers_pictures_and_subjects():
    refs = refs_woman_coat()
    assert [(r.picture, r.subject_index) for r in refs] == [(1, 1), (2, 2)]
    inside = G.assign([G.ImageRef("edit base", "the woman"), G.ImageRef("object", "the dog", new_picture=False)])
    assert [(r.picture, r.subject_index) for r in inside] == [(1, 1), (1, 2)]
    assert G.picture_count(inside) == 1


def test_edit_brief_has_the_three_parts_in_order():
    text = G.build_edit_brief(refs_woman_coat(), "shows <Subject 1> wearing <Subject 2>", "The coat hangs open.")
    assert text.startswith("The woman in <Picture 1> is <Subject 1>. The camel coat in <Picture 2> is <Subject 2>.")
    assert text.index("The target image shows") < text.index("<Subject 1> is partially preserved") < text.index("The coat hangs open.")
    assert "\n" not in text


def test_caption_order_and_quoted_text():
    text = G.build_caption("a lighthouse keeper pouring tea", "inside a round stone room", "medium shot at eye level",
                           "warm lamp light from the left", "a 35mm colour photograph", "",
                           "OPEN LATE | across the top | bold condensed capitals | headline")
    assert text.startswith("A lighthouse keeper pouring tea inside a round stone room.")
    assert 'The headline reads "OPEN LATE" in bold condensed capitals across the top.' in text
    assert text.endswith("A 35mm colour photograph.")
    assert G.build_caption("a lighthouse", no_text=True).endswith(G.NO_TEXT_SENTENCE)


def test_short_instructions_read_as_sentences():
    assert G.short_instruction("replace", "the yellow taxi", "a red van", "parked at the kerb") == \
        "Replace the yellow taxi in <Picture 1> with a red van, parked at the kerb."
    relit = G.short_instruction("relight", "", "night", "the shop window glows")
    assert relit.endswith("framing. The shop window glows.")
    for verb in G.INSTRUCTION_VERBS:
        out = G.short_instruction(verb, "the taxi", "a van", "it stands at the kerb")
        assert out.endswith(".") and ".." not in out and "{" not in out, verb


def test_parse_enhanced_takes_the_caption_out_of_the_answer():
    e = G.parse_enhanced('<think>hmm</think>```json\n{"expanded_caption": "A red van.", "aspect_ratio": "16:9"}\n```')
    assert (e.caption, e.aspect, e.found_json) == ("A red van.", "16:9", True)
    plain = G.parse_enhanced("Just a caption with no json.")
    assert plain.caption == "Just a caption with no json." and not plain.found_json and plain.notes


def test_lint_catches_the_silent_failures():
    raw = G.lint_image_prompt('{"expanded_caption": "x"}', 0)
    assert not raw.ok and "raw JSON" in raw.text()
    dangling = G.lint_image_prompt("Replace the taxi in <Picture 2> with a van.", 1)
    assert not dangling.ok and "<Picture 2>" in dangling.text()
    ok = G.lint_image_prompt(G.build_edit_brief(refs_woman_coat(), "shows <Subject 1> wearing <Subject 2>"), 2)
    assert ok.ok


def test_detect_format_and_llm_brief():
    assert G.detect_format("Everything in <Picture 1> is <Subject 1>. The target image shows a van.") == "edit brief"
    assert G.detect_format("A lighthouse.") == "caption"
    for mode in G.LLM_MODES:
        system, user = G.llm_brief(mode, "ponle un abrigo", "image_1 <Picture 1>", "16:9")
        assert system and "ponle un abrigo" in user


# ----------------------------------------------------------------------------- presets
def test_every_preset_builds_a_clean_prompt_in_both_forms():
    assert len(T.PRESET_NAMES) == 28
    for name in T.PRESET_NAMES:
        r = T.build_image_task(name)
        for form, prompt in (("brief", r.brief), ("instruction", r.instruction)):
            assert prompt.strip(), (name, form)
            check = G.lint_image_prompt(prompt, pictures=len(r.pictures), family=r.family)
            assert check.ok, (name, form, check.text())
        wiring = r.wiring_text()
        assert wiring.splitlines()[0].startswith(name)
        assert "sampling:" in wiring and "prompt enhancer:" in wiring
        assert ("- seed:" in wiring) == bool(r.pictures)


def test_presets_take_the_users_words():
    r = T.build_image_task("replace object", T.ImageTaskContext("the yellow taxi", "a red van"))
    assert "yellow taxi" in r.instruction and "red van" in r.instruction
    assert "<Picture 1>" in r.brief and "red van" in r.brief
    assert len(r.pictures) == 1
    place = T.build_image_task("character in a photographed place")
    assert len(place.pictures) == 2 and "<Picture 2>" in place.instruction


def test_unknown_preset_names_the_valid_ones():
    with pytest.raises(ValueError) as err:
        T.build_image_task("replace an object")
    assert "replace object" in str(err.value)
