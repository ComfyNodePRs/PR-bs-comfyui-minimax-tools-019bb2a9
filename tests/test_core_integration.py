# SPDX-License-Identifier: GPL-3.0-only
"""Optional: run the reference nodes against ComfyUI's real MiniMaxH3ReferenceToVideo.

Needs a ComfyUI checkout and its Python environment, no model files and no GPU:

    set COMFYUI_PATH=C:\\path\\to\\ComfyUI
    <comfy python> -m pytest tests/test_core_integration.py

The clip is a stand-in that records what core hands to the tokenizer, which is exactly the list that decides
which <Picture i> / <Video k> / <Audio j> each reference becomes.
"""
import os
import sys

import pytest

COMFY = os.environ.get("COMFYUI_PATH", "")
pytestmark = pytest.mark.skipif(not os.path.isfile(os.path.join(COMFY, "comfy_extras", "nodes_minimax_h3.py")),
                                reason="set COMFYUI_PATH to a ComfyUI checkout with MiniMax H3 support")


@pytest.fixture(scope="module")
def core():
    if COMFY not in sys.path:
        sys.path.insert(0, COMFY)
    argv, sys.argv = sys.argv, [sys.argv[0], "--cpu"]
    try:
        import comfy_extras.nodes_minimax_h3 as module
    finally:
        sys.argv = argv
    return module


class RecordingClip:
    def tokenize(self, prompt, minimax_ref_items=None, **kwargs):
        self.prompt, self.items = prompt, minimax_ref_items
        return {"prompt": prompt}

    def encode_from_tokens_scheduled(self, tokens):
        import torch
        return [[torch.zeros((1, 1, 8)), {}]]


def _labels(items):
    counters, out = {"image": 0, "video": 0, "audio": 0}, []
    for item in items:
        counters[item["type"]] += 1
        out.append("<%s %d>" % ({"image": "Picture", "video": "Video", "audio": "Audio"}[item["type"]], counters[item["type"]]))
    return out


def test_core_presents_references_in_the_order_we_label_them(core):
    import torch
    from bs_minimax_tools import h3_grammar as G
    from bs_minimax_tools import nodes_refs

    def img(n=1, h=64, w=96):
        return torch.rand((n, h, w, 3))

    def aud(seconds=1.0):
        return {"waveform": torch.zeros((1, 2, int(seconds * 16000))), "sample_rate": 16000}

    ref = nodes_refs.BSH3Reference()
    refs, _ = ref.add("voice timbre", 1, "", "auto", "", "reuse 1:1 (fully_copy)", audio=aud())
    refs, _ = ref.add("motion", 1, "", "auto", "", "reuse 1:1 (fully_copy)", refs=refs, video=img(30))
    refs, _ = ref.add("source video", 0, "", "auto", "", "reuse 1:1 (fully_copy)", refs=refs, video=img(40), audio=aud(1.6))
    refs, _ = ref.add("appearance", 1, "the sailor", "auto", "", "reuse 1:1 (fully_copy)", refs=refs, image=img(2))
    refs, label_map = ref.add("style", 0, "", "auto", "", "reuse 1:1 (fully_copy)", refs=refs, image=img())

    clip = RecordingClip()
    positive, latent, out_map, info = nodes_refs.BSH3ReferenceEncode().encode(clip, "a sailor walks", 1344, 768, 124, "match", False, refs=refs)

    # what core really showed the text encoder, in order
    seen = _labels(clip.items)
    assert seen == ["<Picture 1>", "<Picture 2>", "<Picture 3>", "<Video 1>", "<Audio 1>", "<Video 2>", "<Audio 2>"]

    # what our label map promised for each declared reference
    specs = nodes_refs.specs_of(refs)
    G.assign_labels(specs)
    assert specs[0].labels == {"audio": "<Audio 2>"}                              # standalone voice, declared first, numbered last
    assert specs[1].labels == {"video": "<Video 1>"}
    assert specs[2].labels == {"video": "<Video 2>", "audio": "<Audio 1>"}        # the soundtrack takes <Audio 1>
    assert [s.labels["picture"] for s in specs[3:]] == ["<Picture 1>", "<Picture 2>", "<Picture 3>"]
    promised = sorted(l for s in specs for l in s.labels.values())
    assert promised == sorted(seen)

    # and the latent is a legal H3 AV latent for the requested clip
    samples = latent["samples"]
    assert samples.is_nested and samples.tensors[0].shape[1] == 24
    assert tuple(samples.tensors[0].shape[2:]) == (37, 768 // 16, 1344 // 16)
    assert samples.tensors[1].shape[-1] == 207
    assert positive and out_map == label_map


def test_grid_matches_the_installed_core(core):
    from bs_minimax_tools import h3_grid as g

    for n in range(1, 500):
        frames, latent_t, ticks = core.temporal_shape(n)
        assert (g.align_frame_count(n), g.video_latent_t(frames), g.audio_ticks(frames)) == (frames, latent_t, ticks)
    for w, h in ((16, 9), (9, 16), (1, 1), (4, 3), (21, 9), (1920, 1080), (832, 480), (2.39, 1)):
        assert g.adapt_canvas(w, h) == tuple(core.adapt_canvas(w, h))
    assert (core.FPS, core.AUDIO_LATENT_FPS, core.CANVAS_MULTIPLE, core.BASE_SHORT_EDGE, core.MAX_PIXELS) == \
        (g.FPS, g.AUDIO_LATENT_FPS, g.CANVAS_MULTIPLE, g.BASE_SHORT_EDGE, g.MAX_PIXELS)


def test_multireference_nodes_inside_comfyui(core):
    """The two MultiReference nodes as ComfyUI runs them: growing sockets declared, execute returns refs + label map, encode takes them."""
    import importlib

    import torch
    from bs_minimax_tools import nodes_multi, nodes_refs
    nodes_multi = importlib.reload(nodes_multi)          # comfy_api is importable now
    assert set(nodes_multi.NODE_CLASS_MAPPINGS) == {"BSH3MultiReference", "BSH3ImageMultiReference"}

    video = nodes_multi.NODE_CLASS_MAPPINGS["BSH3MultiReference"]
    spec = video.INPUT_TYPES()["optional"]
    assert spec["pictures"][0] == "COMFY_AUTOGROW_V3" and spec["pictures"][1]["template"]["names"][:2] == ["picture_1", "picture_2"]
    assert len(spec["pictures"][1]["template"]["names"]) == 9 and spec["video_sounds"][1]["template"]["names"] == ["video_1_sound", "video_2_sound", "video_3_sound"]
    assert video.RETURN_TYPES[0] == nodes_refs.REFS and video.CATEGORY == nodes_refs.CATEGORY

    def img(n=1):
        return torch.rand((n, 64, 96, 3))

    aud = {"waveform": torch.zeros((1, 2, 16000)), "sample_rate": 16000}
    out = video.execute(describe="picture 1: the sailor\naudio 1: voice of Subject 1", pictures={"picture_1": img(), "picture_2": img()},
                        videos={"video_1": img(40)}, video_sounds={"video_1_sound": aud}, audios={"audio_1": aud})
    refs, label_map = out.result
    assert out.ui == {"text": [label_map]} and "picture_1" in label_map and "<Audio 2>" in label_map

    clip = RecordingClip()
    nodes_refs.BSH3ReferenceEncode().encode(clip, "a sailor walks", 1344, 768, 124, "match", False, refs=refs)
    # core hands a video's own sound just before the video: the numbers are the ones the label map gives (video_1_sound = <Audio 1>)
    assert _labels(clip.items) == ["<Picture 1>", "<Picture 2>", "<Audio 1>", "<Video 1>", "<Audio 2>"]
    assert [line.split()[0] + " " + " ".join(line.split()[1:3]) for line in label_map.splitlines()][:5] == [
        "picture_1 <Picture 1>", "picture_2 <Picture 2>", "video_1 <Video 1>", "video_1_sound <Audio 1>", "audio_1 <Audio 2>"]

    image = nodes_multi.NODE_CLASS_MAPPINGS["BSH3ImageMultiReference"]
    assert len(image.INPUT_TYPES()["optional"]["pictures"][1]["template"]["names"]) == 16
    refs, label_map = image.execute(describe="picture 2: garment, the camel wool coat", pictures={"picture_1": img(), "picture_2": img()}).result
    assert len(refs) == 2 and "<Subject 1>" in label_map and "garment" in label_map


def test_task_nodes_inside_comfyui(core):
    """The two task nodes as ComfyUI runs them: one menu whose choice brings its own fields, and the prompt of the task out."""
    import importlib

    from bs_minimax_tools import nodes_task, task_fields
    nodes_task = importlib.reload(nodes_task)            # comfy_api is importable now
    assert set(nodes_task.NODE_CLASS_MAPPINGS) == {"BSH3Task", "BSH3ImageTask"}

    video = nodes_task.NODE_CLASS_MAPPINGS["BSH3Task"]
    kind, menu = video.INPUT_TYPES()["required"]["task"]
    assert kind == "COMFY_DYNAMICCOMBO_V3" and [o["key"] for o in menu["options"]] == list(task_fields.VIDEO)
    swap = next(o for o in menu["options"] if o["key"].startswith("character swap"))
    assert list(swap["inputs"]["required"]) == ["who is replaced", "the new character", "the source video has sound"]

    # what the node receives when it runs: the chosen task and the fields of that task, by the names shown on the node
    out = video.execute(task={"task": swap["key"], "who is replaced": "the man in the grey coat", "the new character": "a woman in a red raincoat",
                              "the source video has sound": True}, style="Live-action, cinematic", sound="", scene="", length=124, music="N/A")
    prompt, wiring, check = out.result
    assert prompt.startswith("subject_definitions:") and "a woman in a red raincoat" in prompt and "ref_video_0" in wiring
    assert out.ui == {"text": [check, wiring, prompt]}

    image = nodes_task.NODE_CLASS_MAPPINGS["BSH3ImageTask"]
    kind, menu = image.INPUT_TYPES()["required"]["task"]
    assert [o["key"] for o in menu["options"]] == list(task_fields.IMAGE)
    relight = next(o for o in menu["options"] if o["key"].startswith("relight"))
    brief, wiring, check, instruction = image.execute(task={"task": relight["key"], **{name: "" for name in relight["inputs"]["required"]}}).result
    assert "<Picture 1>" in brief and instruction and len(instruction) < len(brief)


def test_plain_words_typed_on_reference_encode_reach_the_model_as_six_sections(core):
    """The short way: references on one node, the prompt typed in plain words on the encode."""
    import importlib

    import torch
    from bs_minimax_tools import nodes_multi, nodes_refs
    nodes_multi = importlib.reload(nodes_multi)
    refs, _ = nodes_multi.NODE_CLASS_MAPPINGS["BSH3MultiReference"].execute(
        describe="picture 1: a woman in her forties with short silver hair", pictures={"picture_1": torch.rand((1, 64, 96, 3))}).result
    clip = RecordingClip()
    nodes_refs.BSH3ReferenceEncode().encode(clip, "<Subject 1> walks along a wet street and stops at a bookshop window.",
                                            1344, 768, 124, "match", False, refs=refs)
    sent = clip.prompt                                    # what core was asked to tokenize
    assert "subject_definitions:" in sent and "detailed_description:" in sent and "<Subject 1> walks along a wet street" in sent


LAYOUTS = [(719, 209, 39), (719, 277, 56), (719, 73, 22), (719, 124, 39), (736, 226, 56), (1450, 362, 73), (362, 124, 5),
           (719, 90, 39), (719, 124, 124), (124, 209, 39)]


def test_long_take_windows_are_the_ones_core_makes(core):
    """The layout BS H3 Long Take Encode plans is the one MiniMax H3 Context Windows samples, and each window reads its own prompt."""
    import comfy.context_windows as cw
    import comfy.model_base
    from bs_minimax_tools import h3_windows as W

    class Handler:
        pass

    for frames, window, overlap in LAYOUTS:
        p = W.plan(frames, window, overlap)
        handler = Handler()
        # what MiniMaxH3ContextWindowsNode.execute hands to the context handler
        handler.context_length = core.video_latent_t(window)
        handler.context_overlap = min(core.video_latent_t(overlap), handler.context_length - 5)
        total = core.video_latent_t(core.align_frame_count(frames))
        assert (p.latents, p.window_latents, p.overlap_latents) == (total, handler.context_length, handler.context_overlap)
        lists = cw.create_windows_static_standard(total, handler, {})
        assert [(w.latent_start, w.latent_count) for w in p.windows] == [(l[0], len(l)) for l in lists], (frames, window, overlap)
        starts = comfy.model_base.MiniMaxH3._latent_pixel_starts(total)
        assert [(w.frame_start, w.frame_end) for w in p.windows] == [(starts[l[0]], starts[l[-1] + 1]) for l in lists]
        order = W.cond_order(p)
        if len(order) > 1:
            for w, l in zip(p.windows, lists):
                real = cw.IndexListContextWindow(l, dim=2, total_frames=total, context_overlap=handler.context_overlap)
                assert order[real.get_region_index(len(order))] == w.index, (frames, window, overlap, w.index)
        # the two numbers the node hands on give core the same windows again
        assert core.video_latent_t(p.window_frames) == p.window_latents and core.video_latent_t(p.overlap_frames) == p.overlap_latents


def test_long_take_encode_runs_through_core_with_one_conditioning_per_window(core):
    import torch
    from bs_minimax_tools import h3_grammar as G
    from bs_minimax_tools import nodes_refs

    refs = [{"spec": G.RefSpec("image", role="appearance", subject=1, subject_desc="a fighter pilot in a closed helmet"),
             "image": torch.rand((1, 64, 96, 3))}]
    text = ("One continuous aerial shot. <Subject 1> flies the grey jet.\n0: Inside the cockpit, the camera faces <Subject 1>.\n"
            "8: The camera pulls back and passes through the canopy glass.\n12: The jet rolls and dives.\n"
            "22: The camera chases the engines of the second jet.\nsound: jet engines, wind")
    clip = RecordingClip()
    positive, latent, length, overlap, info = nodes_refs.BSH3LongTakeEncode().encode(clip, 896, 512, 719, 209, 39, "match", True, text, refs=refs)
    assert len(positive) == 4 and (length, overlap) == (209, 39)
    video = latent["samples"].tensors[0]
    assert video.shape[2] == core.video_latent_t(719) and tuple(video.shape[3:]) == (32, 56)
    assert "chases the engines" in clip.prompt and [item["type"] for item in clip.items] == ["image"]

    plain = nodes_refs.BSH3LongTakeEncode().encode(RecordingClip(), 896, 512, 719, 277, 56, "match", False,
                                                   "0: A grey jet flies low over the sea.\n15: It climbs into the clouds.")
    assert len(plain[0]) == 3 and plain[1]["samples"].tensors[0].shape[2] == core.video_latent_t(719)
