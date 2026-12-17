# SPDX-License-Identifier: GPL-3.0-only
"""Every task preset must produce a prompt that passes the linter with the wiring it declares."""
import pytest

from bs_minimax_tools import h3_grammar as G
from bs_minimax_tools import h3_tasks as T


@pytest.mark.parametrize("name", T.PRESET_NAMES)
@pytest.mark.parametrize("variant", ["defaults", "filled", "minimal"])
def test_preset_is_clean(name, variant):
    ctx = {
        "defaults": T.TaskContext(),
        "filled": T.TaskContext(subject="the woman in the red coat", target="a tall android with a chrome face",
                                detail="on the table to her left", dialogue="Nos vemos mañana.", language="Spanish",
                                voice="in a low, steady voice", style="Live-action, cinematic", soundscape="Rain on a tin roof.",
                                music="A slow piano motif.", seconds=8.0),
        "minimal": T.TaskContext(source_has_audio=False, use_image=False),
    }[variant]
    result = T.build_task(name, ctx)
    assert "{" not in result.prompt and "}" not in result.prompt, "unresolved placeholder"
    pictures, videos, audios = G.label_counts(result.specs)
    lint = G.lint_prompt(result.prompt, ctx.seconds, pictures, videos, audios)
    assert lint.ok, lint.text()
    assert not [w for w in lint.warnings if "never named" in w or "negations" in w], lint.text()
    assert result.route in ("ref", "masked", "base")
    assert result.wiring and "Route" in result.wiring_text() or result.route == "base"
    if result.route == "base":
        assert G.detect_format(result.prompt) == "base"
    if result.specs:
        assert G.detect_format(result.prompt) == "ref"


def test_character_swap_numbers_the_soundtrack_first():
    r = T.build_task("character swap", T.TaskContext(subject="the man", target="the knight"))
    assert "[video editing + reference generation + audio reuse] The target video is an edited version of <Video 1>." in r.prompt
    assert "<Audio 1> is the original soundtrack of <Video 1>." in r.prompt
    assert "<Subject 1> is the knight depicted in <Picture 1>." in r.prompt
    silent = T.build_task("character swap", T.TaskContext(source_has_audio=False))
    assert "<Audio" not in silent.prompt and "[video editing + reference generation]" in silent.prompt


def test_voice_presets():
    exact = T.build_task("exact voice (audio reuse)", T.TaskContext(dialogue="Buenos días.", language="Spanish"))
    assert "[reference generation + audio reuse]" in exact.prompt
    assert "<Audio 1>: fully_copy - <Audio 1> is reused 1:1" in exact.prompt
    assert "<d>[Spanish] Buenos días.</d>" in exact.prompt
    timbre = T.build_task("voice timbre (audio reference)", T.TaskContext(dialogue="Buenos días.", language="Spanish"))
    assert "[reference generation + audio reference]" in timbre.prompt
    assert "<Audio 1> is the voice-timbre reference for <Subject 1> (S1)." in timbre.prompt
    assert "<Audio 1>: reference - " in timbre.prompt
    assert "in the voice referenced from <Audio 1>" in timbre.prompt


def test_scene_override_keeps_fixed_sections():
    r = T.build_task("motion transfer", T.TaskContext(scene="<Subject 1> spins twice in an empty warehouse, copying <Video 1>."))
    assert "[Shot 1] <Subject 1> spins twice in an empty warehouse, copying <Video 1>." in r.prompt
    assert "<Video 1>: attribute_transfer - " in r.prompt


def test_unknown_preset():
    with pytest.raises(ValueError):
        T.build_task("teleport", T.TaskContext())


def test_llm_brief():
    system, user = T.llm_brief("ref", "Un marinero saluda", "ref_image_0 -> <Picture 1>  (appearance)", "5.17")
    assert "subject_definitions" in system and "retention_analysis" in system
    assert "<Picture 1>" in user and "5.17" in user and "Un marinero saluda" in user
    line = G.instruction_line("i2va")
    system, user = T.llm_brief("base", "A dog runs", "", "5.17", line)
    assert "integrated_multimodal_description" in system and "subject_definitions" not in system
    assert line in user
    with pytest.raises(ValueError):
        T.llm_brief("poem", "x")


@pytest.mark.parametrize("name", T.PRESET_NAMES)
def test_prefix_follows_the_declared_references(name):
    r = T.build_task(name, T.TaskContext())
    if r.specs:
        expected = G.task_prefix(G.infer_task_types(r.specs))
        assert G.split_sections(r.prompt)["summary"].startswith(expected + " "), r.prompt


def test_a_scene_of_your_own_keeps_the_dialogue():
    ctx = T.TaskContext(subject="a woman with silver hair", scene="A medium close-up of her in a doorway", dialogue="Hoy cerramos pronto. Vuelve mañana.",
                        language="Spanish", voice="in a calm voice")
    shot = T.build_task("consistent character", ctx).prompt.split("detailed_description:")[1].split("overall_soundscape:")[0]
    assert "[Shot 1] A medium close-up of her in a doorway. <Subject 1> (S1) says in a calm voice, <d>[Spanish] Hoy cerramos pronto. Vuelve mañana.</d>" in shot
    own = T.TaskContext(scene="She whispers (S1): <d>[English] Later.</d>", dialogue="Something else.")
    assert T.build_task("consistent character", own).prompt.count("<d>") == 1          # a scene with its own line is left alone
    assert "<d>" not in T.build_task("consistent character", T.TaskContext(scene="She waits.")).prompt
    dub = T.build_task("dub / lipsync (masked)", T.TaskContext(scene="The same close-up", dialogue="Welcome back."))
    assert "The same close-up. The presenter (S1) now says: <d>[English] Welcome back.</d>" in dub.prompt


def test_zone_refine_preset_with_and_without_a_reference():
    ctx = T.TaskContext(subject="the lit destination sign of a red tram", target="comes closer along the wet street",
                        detail='the amber letters read "CENTRO 12" and keep their shape on every frame', use_image=False)
    plain = T.build_task("zone refine (crop, mask)", ctx)
    assert plain.route == "masked" and '"CENTRO 12"' in plain.prompt and "integrated_multimodal_description" in plain.prompt
    assert any("H3 Stable Crop (aspect" in w for w in plain.wiring) and any("Image To Video" in w for w in plain.wiring)
    assert not any("Reference To Video" in w for w in plain.wiring) and any("H3 Stable Stitch" in w for w in plain.wiring)
    ref = T.build_task("zone refine (crop, mask)", T.TaskContext(subject=ctx.subject, target=ctx.target, detail=ctx.detail, use_image=True))
    assert ref.route == "ref" and "<Picture 1>" in ref.prompt and "subject_definitions:" in ref.prompt
    assert any("ref_image_0" in w for w in ref.wiring) and any("H3 Pass Spans" in w for w in ref.wiring)
    assert "zone refine (crop, mask)" in T.PRESET_NAMES
