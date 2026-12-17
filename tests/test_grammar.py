# SPDX-License-Identifier: GPL-3.0-only
"""Prompt grammar: fixed lines, label numbering, the six sections and the linter."""
import pytest

from bs_minimax_tools import h3_grammar as G


def test_instruction_lines_are_the_official_ones():
    assert G.instruction_line("t2va") == ""
    assert G.instruction_line("i2va") == "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."
    assert G.instruction_line("fl2va", "8.00", 1) == (
        "How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark "
        "of the target video; Picture 2 (from Shot 1) aligns with the 8.00-second mark of the target video.")
    assert G.instruction_line("l2va", "5.17", 3) == (
        "How the reference pictures align with the target video — <Picture 1> (from [Shot 3]) aligns with the 5.17-second "
        "mark of the target video.")
    with pytest.raises(ValueError):
        G.instruction_line("fl2va", "5.2", 1)


def test_time_format():
    assert G.fmt_ts(3.5) == "00:03.500"
    assert G.fmt_ts(65.25) == "01:05.250"
    assert G.parse_ts("00:03.500") == 3.5
    assert G.parse_ts("01:05.25") == 65.25


def test_camera_clause():
    assert G.camera_clause("push in", "small", "slow", "toward the folded letter in her hands") == \
        "The camera pushes in with small amplitude at slow speed toward the folded letter in her hands."
    assert G.camera_clause("pan right", "large", "fast", ", revealing the open doorway") == \
        "The camera pans right with large amplitude at fast speed, revealing the open doorway."
    assert G.camera_clause("static", "large", "fast") == "The camera holds a static shot."
    with pytest.raises(ValueError):
        G.camera_clause("dolly zoom")


def test_dialogue_line():
    line = G.dialogue_line("The young woman with a quiet, breathy voice", 1, "I get off at the next station.")
    assert line == "The young woman with a quiet, breathy voice (S1) says: <d>[English] I get off at the next station.</d>"
    vo = G.dialogue_line("The man", 1, "I still remember that road.", voiceover=True)
    assert vo.startswith("The man (S1) says in an off-screen voiceover: <d>[English] I still remember that road.</d>")
    assert "lips remain completely closed" in vo
    subj = G.dialogue_line("<Subject 3>", 1, "Hola.", "Spanish", delivery="in the voice referenced from <Audio 1>")
    assert subj == "<Subject 3> (S1) says in the voice referenced from <Audio 1>: <d>[Spanish] Hola.</d>"
    assert G.speaker_tag([1, 2]) == "(S1,S2)"
    with pytest.raises(ValueError):
        G.dialogue_line("The man", 1, "<d>hi</d>")
    with pytest.raises(ValueError):
        G.dialogue_line("", 1, "hi")


def test_base_prompt_layout():
    shots = [G.Shot("A medium-wide shot frames a baker opening the shutters."),
             G.Shot("a close-up of the loaf.", 5.0, "the camera cuts to")]
    prompt = G.build_base_prompt("t2va", shots, "Shutters scrape.", "", "Live-action, cinematic")
    lines = prompt.split("\n")
    assert len(lines) == 3
    assert lines[0] == ("integrated_multimodal_description: [Shot 1] Live-action, cinematic, a medium-wide shot frames a baker "
                        "opening the shutters. [Shot 2] At 00:05.000, the camera cuts to a close-up of the loaf.")
    assert lines[1] == "overall_soundscape: Shutters scrape."
    assert lines[2] == "non_diegetic_music: N/A"
    fl = G.build_base_prompt("fl2va", shots, "Rain.", "N/A", "", "8.00")
    assert fl.split("\n")[0].endswith("Picture 2 (from Shot 2) aligns with the 8.00-second mark of the target video.")
    assert fl.split("\n")[1] == ""
    assert G.lint_prompt(fl, 8.0).ok


def test_base_mode_for():
    assert [G.base_mode_for(a, b) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))] == ["t2va", "i2va", "fl2va", "l2va"]


def test_shot_needs_cut_time_and_keeps_names():
    with pytest.raises(ValueError):
        G.shots_text([G.Shot("One."), G.Shot("Two.")])
    text = G.shots_text([G.Shot("Maria walks in."), G.Shot("<Subject 1> sits.", 2.0)], "Cinematic")
    assert text == "[Shot 1] Cinematic, Maria walks in. [Shot 2] At 00:02.000, <Subject 1> sits."


def test_label_numbering_follows_core_order():
    # declared out of order on purpose: core presents images, then videos (soundtrack label first), then audio
    specs = [G.RefSpec("audio", "voice timbre", subject=1),
             G.RefSpec("video", "source video", has_audio=True),
             G.RefSpec("image", "appearance", subject=1, subject_desc="the sailor"),
             G.RefSpec("video", "motion"),
             G.RefSpec("video", "camera", has_audio=True),
             G.RefSpec("image", "style")]
    ordered = G.assign_labels(specs)
    assert [s.kind for s in ordered] == ["image", "image", "video", "video", "video", "audio"]
    assert specs[2].labels == {"picture": "<Picture 1>"}
    assert specs[5].labels == {"picture": "<Picture 2>"}
    assert specs[1].labels == {"video": "<Video 1>", "audio": "<Audio 1>"}
    assert specs[3].labels == {"video": "<Video 2>"}
    assert specs[4].labels == {"video": "<Video 3>", "audio": "<Audio 2>"}
    assert specs[0].labels == {"audio": "<Audio 3>"}     # standalone audio comes after every soundtrack
    assert G.label_counts(specs) == (2, 3, 3)
    text = G.label_map_text(specs)
    assert "ref_video_audio_0 -> <Audio 1>" in text and "ref_video_audio_2 -> <Audio 2>" in text and "ref_audio_0 -> <Audio 3>" in text


def test_reference_limits():
    with pytest.raises(ValueError):
        G.assign_labels([G.RefSpec("image") for _ in range(10)])
    with pytest.raises(ValueError):
        G.assign_labels([G.RefSpec("video") for _ in range(4)])
    with pytest.raises(ValueError):
        G.RefSpec("hologram")


def test_task_types():
    specs = [G.RefSpec("video", "source video", has_audio=True), G.RefSpec("image", "appearance", subject=1),
             G.RefSpec("audio", "voice timbre", subject=1)]
    assert G.infer_task_types(specs) == ["video editing", "reference generation", "audio reference", "audio reuse"]
    assert G.task_prefix(["audio reuse", "video editing"]) == "[video editing + audio reuse]"
    assert G.infer_task_types([G.RefSpec("image", "first frame")]) == ["keyframe completion"]
    assert G.infer_task_types([G.RefSpec("video", "continuation source")]) == ["video continuation"]
    assert G.infer_task_types([G.RefSpec("audio", "exact speech")]) == ["audio reuse"]


def _official_style_specs():
    return [G.RefSpec("image", "environment", subject=1, subject_desc="the coffee-shop environment"),
            G.RefSpec("image", "appearance", subject=2, subject_desc="the fluffy white Samoyed"),
            G.RefSpec("image", "appearance", subject=2),
            G.RefSpec("video", "appearance", subject=3, subject_desc="the young blonde woman"),
            G.RefSpec("audio", "voice timbre", subject=3)]


def test_reference_prompt_sections():
    specs = _official_style_specs()
    shots = [G.Shot("A medium shot establishes <Subject 1>. <Subject 3> (S3) sits on the sofa."),
             G.Shot("a close-up of <Subject 2>.", 3.0, "the shot cuts to")]
    prompt = G.build_reference_prompt(specs, "The target video shows <Subject 3> in <Subject 1> with <Subject 2>.", shots,
                                      "Soft indoor room tone.", "N/A", "A realistic sitcom style with warm indoor lighting")
    sec = G.split_sections(prompt)
    assert sec["_order"] == list(G.REF_FIELDS)
    defs = sec["subject_definitions"].split("\n")
    assert defs[0] == "<Subject 1> is the coffee-shop environment depicted in <Picture 1>."
    assert defs[1] == "<Subject 2> is the fluffy white Samoyed depicted in <Picture 2> and <Picture 3>."
    assert defs[2] == "<Subject 3> is the young blonde woman in <Video 1>."
    assert defs[3] == "<Audio 1> is the voice-timbre reference for <Subject 3> (S3)."
    assert sec["summary"].startswith("[reference generation + audio reference] The target video shows")
    ret = sec["retention_analysis"].split("\n")
    assert ret[0].startswith("<Subject 1> (appears in [Shot 1], [Shot 2]): partially_preserved - ")
    assert ret[1].startswith("<Subject 2> (appears in [Shot 1], [Shot 2]): fully_preserved - ")
    assert ret[-1] == "<Audio 1>: reference - its vocal timbre guides the voice of <Subject 3> without copying the original signal."
    assert len([r for r in ret if r.startswith("<Subject 2>")]) == 1
    detail = sec["detailed_description"].split("\n")
    assert detail[0] == "A realistic sitcom style with warm indoor lighting."
    assert detail[1].startswith("[Shot 1] A medium shot") and detail[2].startswith("[Shot 2] At 00:03.000, the shot cuts to a close-up")
    assert sec["non_diegetic_music"] == "N/A"
    assert G.lint_prompt(prompt, 5.17, 3, 1, 1).ok


def test_video_editing_summary_opener():
    specs = [G.RefSpec("image", "appearance", subject=1, subject_desc="the new hero"), G.RefSpec("video", "source video", has_audio=True)]
    prompt = G.build_reference_prompt(specs, "Replace the man with <Subject 1>.", [G.Shot("The same shot with <Subject 1>.")], "Street.")
    summary = G.split_sections(prompt)["summary"]
    assert summary == "[video editing + reference generation + audio reuse] The target video is an edited version of <Video 1>. Replace the man with <Subject 1>."
    assert "<Audio 1>: fully_copy - <Audio 1> is reused 1:1 as the target video's complete final audio track." in prompt
    again = G.build_reference_prompt(specs, "The target video is an edited version of <Video 1>. Done.", [G.Shot("X <Subject 1>.")], "S.")
    assert again.count("edited version of") == 1


def test_motion_subject_definition():
    specs = [G.RefSpec("image", "appearance", subject=1, subject_desc="the robot"), G.RefSpec("video", "motion", subject=1)]
    text = G.subject_definitions(specs)
    assert text == "<Subject 1> is the robot whose appearance comes from <Picture 1> and whose motion comes from <Video 1>."
    ret = G.retention_analysis(specs)
    assert "<Video 1>: attribute_transfer - " in ret and "<Subject 1> (appears in [Shot 1]): fully_preserved" in ret


GOOD_REF = """subject_definitions:
<Subject 1> is the sailor depicted in <Picture 1>.

summary:
[reference generation] <Subject 1> walks along the pier.

retention_analysis:
<Subject 1> (appears in [Shot 1], [Shot 2]): fully_preserved - identity is retained.

detailed_description:
[Shot 1] <Subject 1> (S1) walks and says, <d>[English] Morning.</d>
[Shot 2] At 00:03.000, the camera cuts to a close-up of <Subject 1>.

overall_soundscape:
Waves and gulls.

non_diegetic_music:
N/A"""


def test_lint_accepts_a_good_prompt():
    res = G.lint_prompt(GOOD_REF, 5.17, 1, 0, 0)
    assert res.ok and not res.warnings, res.text()
    assert G.detect_format(GOOD_REF) == "ref"


@pytest.mark.parametrize("change, expected", [
    (("<Picture 1>", "<Picture 2>"), "<Picture 2> is used but only 1"),
    (("<Subject 1> is the sailor", "<Subject 2> is the sailor"), "<Subject 1> is used but not defined"),
    (("Morning.</d>", "Morning."), "unbalanced dialogue tags"),
    (("<d>[English] Morning.</d>", "<d>Morning.</d>"), "dialogue without a language tag"),
    (("At 00:03.000", "At 00:09.000"), "past the clip"),
    (("[Shot 2] At 00:03.000, the camera cuts to", "[Shot 2] Then"), "[Shot 2] needs a cut time"),
    (("[Shot 2]", "[Shot 3]"), "not sequential"),
    (("fully_preserved", "mostly_kept"), "unknown retention marker"),
    (("[reference generation]", "[character swap]"), "unknown task type"),
    (("overall_soundscape:\nWaves and gulls.\n\n", ""), "missing section 'overall_soundscape:'"),
    (("<Picture 1>", "<picture_1>"), "malformed label"),
])
def test_lint_catches(change, expected):
    bad = GOOD_REF.replace(*change)
    assert bad != GOOD_REF
    res = G.lint_prompt(bad, 5.17, 1, 0, 0)
    assert not res.ok and any(expected in e for e in res.errors), res.text()


def test_lint_warnings():
    assert any("never named" in w for w in G.lint_prompt(GOOD_REF, 5.17, 2, 0, 0).warnings)
    neg = GOOD_REF.replace("walks and says", "walks without a hat and says")
    assert any("negations" in w for w in G.lint_prompt(neg, 5.17, 1, 0, 0).warnings)
    short = GOOD_REF.replace("At 00:03.000", "At 00:00.500")
    assert any("very short shots" in w for w in G.lint_prompt(short, 5.17, 1, 0, 0).warnings)
    empty = GOOD_REF.replace("Waves and gulls.", "")
    assert any("overall_soundscape is empty" in w for w in G.lint_prompt(empty, 5.17, 1, 0, 0).warnings)


def test_lint_editing_and_markers():
    bad = GOOD_REF.replace("[reference generation] <Subject 1> walks", "[video editing] <Subject 1> walks")
    assert any("must begin" in e for e in G.lint_prompt(bad).errors)
    swapped = GOOD_REF.replace("retention_analysis:\n", "retention_analysis:\n<Audio 1>: fully_preserved - kept.\n")
    assert any("visual marker" in e for e in G.lint_prompt(swapped).errors)


def test_lint_base_and_free():
    base = "integrated_multimodal_description: [Shot 1] Cinematic, a dog runs.\noverall_soundscape: Wind.\nnon_diegetic_music: N/A"
    assert G.lint_prompt(base, 5.17).ok and G.detect_format(base) == "base"
    wrong = G.instruction_line("fl2va", "8.00", 1) + "\n\n" + base
    assert any("the clip lasts 5.17" in e for e in G.lint_prompt(wrong, 5.17).errors)
    assert G.lint_prompt(wrong, 8.0).ok
    free = G.lint_prompt("a dog runs on the beach")
    assert free.ok and "free-form" in free.text()
    assert not G.lint_prompt("   ").ok


def test_beats_are_checked_against_the_clip():
    base = ("integrated_multimodal_description: [Shot 1] Cinematic. From 00:00.000 to 00:00.800, she turns. From 00:04.000 to 00:07.000, she leaves.\n"
            "overall_soundscape: Wind.\nnon_diegetic_music: N/A")
    assert any("past the clip" in e for e in G.lint_prompt(base, 5.17).errors)
    assert G.lint_prompt(base, 8.0).ok
