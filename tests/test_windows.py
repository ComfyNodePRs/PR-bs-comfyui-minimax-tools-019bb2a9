# SPDX-License-Identifier: GPL-3.0-only
"""Long takes: the window layout that mirrors core's MiniMax H3 Context Windows, and the prompt each window gets."""
import pytest

from bs_minimax_tools import h3_grammar as G
from bs_minimax_tools import h3_windows as W
from bs_minimax_tools import nodes_refs

TAKE = """One continuous aerial shot. <Subject 1> flies the grey jet.
0: Inside the cockpit, the camera faces <Subject 1>.
8: The camera pulls back and passes through the canopy glass.
12: The jet rolls and dives.
22: The camera chases the engines of the second jet.
sound: jet engines, wind
style: Live-action, cinematic"""


def pilot():
    return [G.RefSpec("image", role="appearance", subject=1, subject_desc="a fighter pilot in a closed helmet")]


def test_latents_and_frames_follow_the_17_frame_blocks():
    assert W.pixel_starts(7) == [0, 1, 5, 9, 13, 17, 18, 22]
    assert W.frames_of_latents(37) == 124 and W.frames_of_latents(62) == 209


def test_thirty_seconds_in_four_even_windows():
    p = W.plan(719, 209, 39)
    assert (p.frames, p.latents, p.window_latents, p.overlap_latents, p.exact) == (719, 212, 62, 12, True)
    assert [(w.frame_start, w.frame_end) for w in p.windows] == [(0, 209), (170, 379), (340, 549), (510, 719)]
    assert all(w.frames == 209 for w in p.windows)
    assert (p.window_frames, p.overlap_frames) == (209, 39)


def test_three_windows_and_the_layouts_that_cover_evenly():
    p = W.plan(719, 277, 56)
    assert [w.latent_start for w in p.windows] == [0, 65, 130] and p.exact
    layouts = W.exact_layouts(719, limit=50)
    assert (3, 277, 56) in layouts and (4, 209, 39) in layouts and (8, 124, 39) in layouts
    for count, window, overlap in layouts:
        q = W.plan(719, window, overlap)
        assert q.exact and len(q.windows) == count


def test_the_last_window_is_moved_back_to_end_with_the_video():
    p = W.plan(719, 73, 22)
    assert not p.exact and len(p.windows) == 14
    assert p.windows[-1].frame_end == 719 and p.windows[-1].frames == 73
    assert "moved back" in W.describe(p) and "even layouts" in W.describe(p)


def test_a_video_that_fits_in_one_window_has_one():
    p = W.plan(124, 209, 39)
    assert len(p.windows) == 1 and p.windows[0].frames == 124
    assert W.cond_order(p) == [0] and "does nothing" in W.describe(p)


def test_overlap_never_leaves_less_than_a_block_of_new_frames():
    p = W.plan(719, 124, 124)
    assert p.overlap_latents == p.window_latents - 5


@pytest.mark.parametrize("frames,window,overlap", [(719, 209, 39), (719, 277, 56), (719, 73, 22), (719, 124, 39), (736, 226, 56),
                                                   (1450, 362, 73), (362, 124, 5), (719, 90, 39), (2896, 124, 22)])
def test_every_window_gets_its_own_conditioning(frames, window, overlap):
    p = W.plan(frames, window, overlap)
    order = W.cond_order(p)
    picked = [order[W.region_index(w, p.latents, len(order))] for w in p.windows]
    assert picked == list(range(len(p.windows)))


def test_beats_take_their_seconds_and_the_lines_before_them_are_for_every_window():
    always, beats, notes = W.beats_from_text(W.L.split_extras(TAKE)[0], 29.96)
    assert always == "One continuous aerial shot. <Subject 1> flies the grey jet."
    assert [(b.start, b.end) for b in beats] == [(0, 8), (8, 12), (12, 22), (22, 29.96)] and not notes
    with pytest.raises(ValueError, match="must grow"):
        W.beats_from_text("0: a\n5: b\n3: c", 30)
    _, kept, late = W.beats_from_text("0: a\n40: b", 30)
    assert len(kept) == 1 and "past the end" in late[0]


def test_each_window_is_told_what_happens_while_it_runs_on_its_own_clock():
    p = W.plan(719, 209, 39)
    always, beats, _ = W.beats_from_text(W.L.split_extras(TAKE)[0], p.seconds)
    told = [W.window_text(always, beats, w) for w in p.windows]
    assert all(t.startswith("One continuous aerial shot. <Subject 1> flies the grey jet.") for t in told)
    assert "In the first 8 seconds: Inside the cockpit" in told[0] and "From 8 s to the end: The camera pulls back" in told[0]
    assert "From 0.9 s to 4.9 s: The camera pulls back" in told[1] and "From 4.9 s to the end: The jet rolls" in told[1]
    assert "chases the engines" not in told[1] and "cockpit" not in told[2]
    assert told[3].endswith("From 0.8 s to the end: The camera chases the engines of the second jet.")


def test_one_beat_over_the_whole_window_is_told_plainly():
    p = W.plan(719, 124, 39)
    always, beats, _ = W.beats_from_text("0: Inside the cockpit.\n20: The camera chases the engines.", p.seconds)
    assert W.window_text(always, beats, p.windows[0]) == "Inside the cockpit."


def test_window_prompts_are_six_sections_with_the_references_and_the_same_sound():
    p = W.plan(719, 209, 39)
    prompts, check, ok = W.window_prompts(TAKE, p, specs=pilot())
    assert ok and len(prompts) == 4 and len(set(prompts)) == 4
    for prompt in prompts:
        assert prompt.startswith("subject_definitions:") and "<Picture 1>" in prompt
        assert "overall_soundscape:\njet engines, wind" in prompt and "Live-action, cinematic." in prompt
    assert "window 3, 14.2-22.9 s:" in check


def test_a_text_without_seconds_goes_to_every_window_with_a_warning():
    p = W.plan(719, 209, 39)
    prompts, check, ok = W.window_prompts("<Subject 1> flies the grey jet over the sea.", p, specs=pilot())
    assert len(set(prompts)) == 1 and "no line starts with a second" in check


def test_a_finished_prompt_is_used_as_written_in_every_window():
    p = W.plan(719, 209, 39)
    finished = W.window_prompts(TAKE, p, specs=pilot())[0][0]
    prompts, check, ok = W.window_prompts(finished, p, specs=pilot())
    assert prompts == [finished] * 4 and "used as written" in check


def test_a_window_with_nothing_written_stops_with_what_to_do():
    p = W.plan(719, 124, 39)
    with pytest.raises(ValueError, match="nothing is written for the window"):
        W.window_prompts("12: The jet rolls and dives.", p)


class FakeOutput:
    def __init__(self, *values):
        self.result = values


class FakeRef:
    calls = []

    @classmethod
    def execute(cls, clip, prompt, width, height, length, ref_image_size="match", vae=None, audio_vae=None,
                ref_images=None, ref_videos=None, ref_video_audios=None, ref_audios=None):
        cls.calls.append(dict(prompt=prompt, size=(width, height, length), images=ref_images, vae=vae))
        return FakeOutput([["COND %d" % len(cls.calls), {}]], {"samples": "LATENT"})


class FakeText:
    calls = []

    @classmethod
    def execute(cls, clip, vae, prompt, width, height, length, first_frame=None, last_frame=None):
        cls.calls.append(dict(prompt=prompt, size=(width, height, length)))
        return FakeOutput([["TEXT %d" % len(cls.calls), {}]], {"samples": "LATENT"})


def test_long_take_encode_sends_one_conditioning_per_window(monkeypatch):
    monkeypatch.setattr(nodes_refs, "_core_reference_node", lambda: FakeRef)
    FakeRef.calls.clear()
    refs = [{"spec": pilot()[0], "image": "PICTURE"}]
    positive, latent, length, overlap, info = nodes_refs.BSH3LongTakeEncode().encode(
        "CLIP", 2048, 1152, 719, 209, 39, "match", True, TAKE, refs=refs, vae="VAE")
    assert [c[0] for c in positive] == ["COND 1", "COND 2", "COND 3", "COND 4"]
    assert (length, overlap) == (209, 39) and latent == {"samples": "LATENT"}
    assert all(call["size"] == (2048, 1152, 719) and call["images"] == {"ref_image_0": "PICTURE"} for call in FakeRef.calls)
    assert "From 8 s to the end: The camera pulls back" in FakeRef.calls[0]["prompt"]
    assert info.startswith("719 frames (29.96 s) in 4 windows of 209 frames") and "split_conds_to_windows on" in info and "<Picture 1>" in info


def test_long_take_encode_without_references_goes_through_the_text_node(monkeypatch):
    monkeypatch.setattr(nodes_refs, "_core_text_node", lambda: FakeText)
    FakeText.calls.clear()
    text = "0: A grey jet flies low over the sea.\n15: It climbs into the clouds.\nsound: jet engine"
    positive, latent, length, overlap, info = nodes_refs.BSH3LongTakeEncode().encode("CLIP", 896, 512, 719, 277, 56, "match", False, text)
    assert len(positive) == 3 and len(FakeText.calls) == 3 and (length, overlap) == (277, 56)
    assert FakeText.calls[0]["prompt"].startswith("Generate a video") or "integrated_multimodal_description" in FakeText.calls[0]["prompt"]


def test_long_take_encode_with_one_prompt_for_all_encodes_once(monkeypatch):
    monkeypatch.setattr(nodes_refs, "_core_reference_node", lambda: FakeRef)
    FakeRef.calls.clear()
    refs = [{"spec": pilot()[0], "image": "PICTURE"}]
    positive, *_ = nodes_refs.BSH3LongTakeEncode().encode("CLIP", 896, 512, 719, 209, 39, "match", False,
                                                           "<Subject 1> flies the grey jet over the sea.", refs=refs)
    assert len(FakeRef.calls) == 1 and len(positive) == 1


def test_long_take_encode_keeps_its_prompt_last_and_folds_the_rare_settings():
    from bs_minimax_tools import nodes as all_nodes
    cls = all_nodes.NODE_CLASS_MAPPINGS["BSH3LongTakeEncode"]
    required = cls.INPUT_TYPES()["required"]
    assert list(required)[-1] == "prompt" and required["prompt"][1]["placeholder"]
    assert required["ref_image_size"][1].get("advanced") and required["strict"][1].get("advanced")
    assert not required["window"][1].get("advanced") and not required["overlap"][1].get("advanced")
    assert all_nodes.NODE_DISPLAY_NAME_MAPPINGS["BSH3LongTakeEncode"] == "BS H3 Long Take Encode"
