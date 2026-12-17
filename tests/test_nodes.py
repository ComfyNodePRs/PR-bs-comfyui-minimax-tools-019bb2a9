# SPDX-License-Identifier: GPL-3.0-only
"""Node-level behaviour with a stand-in for ComfyUI core's reference node."""
import pytest

from bs_minimax_tools import h3_grammar as G
from bs_minimax_tools import nodes as all_nodes
from bs_minimax_tools import nodes_media, nodes_plan, nodes_prompt, nodes_refs

torch = pytest.importorskip("torch")


def img(n=1, h=32, w=32):
    return torch.zeros((n, h, w, 3))


def aud(seconds=1.0, sr=8000):
    return {"waveform": torch.zeros((1, 1, int(seconds * sr))), "sample_rate": sr}


# ----------------------------------------------------------------------------- registration
def test_every_node_is_registered_and_well_formed():
    assert len(all_nodes.NODE_CLASS_MAPPINGS) == 42
    assert set(all_nodes.NODE_CLASS_MAPPINGS) == set(all_nodes.NODE_DISPLAY_NAME_MAPPINGS)
    for name, cls in all_nodes.NODE_CLASS_MAPPINGS.items():
        assert name.startswith("BSH3")
        assert all_nodes.NODE_DISPLAY_NAME_MAPPINGS[name].startswith("BS ")
        spec = cls.INPUT_TYPES()
        assert set(spec) <= {"required", "optional"}
        for group in spec.values():
            for key, value in group.items():
                assert isinstance(value, tuple) and value, (name, key)
                if isinstance(value[0], list):
                    assert value[0], (name, key)
                    if len(value) > 1 and "default" in value[1]:
                        assert value[1]["default"] in value[0], (name, key)
        assert len(cls.RETURN_TYPES) == len(cls.RETURN_NAMES), name
        assert callable(getattr(cls, cls.FUNCTION)), name
        assert callable(getattr(cls, getattr(cls, "IMPL", cls.FUNCTION))), name
        assert cls.CATEGORY.startswith(("Bone-Studio/MiniMax H3/", "Bone-Studio/MiniMax H3 Image/")), name
        assert cls.DESCRIPTION, name


def test_function_signatures_accept_their_inputs():
    import inspect
    for name, cls in all_nodes.NODE_CLASS_MAPPINGS.items():
        spec = cls.INPUT_TYPES()
        params = inspect.signature(getattr(cls, getattr(cls, "IMPL", cls.FUNCTION))).parameters
        for key in spec.get("required", {}):
            assert key in params, (name, key)
        for key in spec.get("optional", {}):
            assert key in params and params[key].default is not inspect.Parameter.empty, (name, key)
        for key in params:
            if key != "self" and params[key].kind is not inspect.Parameter.VAR_KEYWORD:       # **retired: inputs a node no longer has
                assert key in spec.get("required", {}) or key in spec.get("optional", {}), (name, key)


# ----------------------------------------------------------------------------- plan
def test_plan_node():
    out = nodes_plan.BSH3Plan().plan(5.0, "16:9", "final (768)", "nearest")
    assert out[:3] == (1344, 768, 124) and out[4] == "5.17"
    assert nodes_plan.BSH3Plan().plan(5.0, "from image", "final (768)", "nearest", image=img(1, 1920, 1080))[:2] == (768, 1344)
    assert nodes_plan.BSH3Plan().plan(5.0, "custom", "draft (480)", "nearest", custom_aspect="1:1")[:2] == (480, 480)
    with pytest.raises(ValueError):
        nodes_plan.BSH3Plan().plan(5.0, "from image", "final (768)", "nearest")


def test_guide_positions_node():
    out = nodes_plan.BSH3GuidePositions().positions(124, "0, 2.5, end", True)
    assert out[0] == "0, 68, 123" and out[1] == 3
    assert out[2:8] == (0, 68, 123, 123, 123, 123)


def test_until_info_node():
    sigma, guided, inverse, info = nodes_plan.BSH3UntilInfo().info(0.85, 20, 12.0, 0.0)
    assert sigma == pytest.approx(0.679, abs=1e-3) and guided == 17 and inverse == 0.85
    sigma, guided, inverse, info = nodes_plan.BSH3UntilInfo().info(0.5, 6, 12.0, 0.571,
                                                                    sigmas=torch.tensor([1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0]))
    assert guided == 2 and inverse == pytest.approx(0.9, abs=2e-3) and "2 of 6 steps" in info


# ----------------------------------------------------------------------------- media
class FakeVideo:
    def __init__(self, images, audio, fps):
        self.images, self.audio, self.frame_rate = images, audio, fps

    def get_components(self):
        return self


def test_conform_video_node_reads_a_video_and_keeps_audio_in_step():
    from fractions import Fraction
    video = FakeVideo(torch.rand((60, 48, 80, 3)), aud(2.0), Fraction(30, 1))
    images, audio, width, height, length, text, info = nodes_media.BSH3ConformVideo().conform(
        "nearest", 0, "from clip aspect", "preview (384)", 1344, 768, "crop (fill)", 24.0, video=video)
    assert length == 56 and images.shape[0] == 56 and (images.shape[2], images.shape[1]) == (width, height)
    assert width % 32 == 0 and height == 384
    assert audio["waveform"].shape[-1] == round(56 / 24 * 8000) and text == "2.33"
    assert "retimed" in info
    images, audio, *_ = nodes_media.BSH3ConformVideo().conform("nearest", 0, "keep size", "final (768)", 0, 0, "crop (fill)", 24.0, images=torch.rand((10, 8, 8, 3)))
    assert images.shape == (5, 8, 8, 3) and audio is None
    with pytest.raises(ValueError):
        nodes_media.BSH3ConformVideo().conform("nearest", 0, "keep size", "final (768)", 0, 0, "crop (fill)", 24.0)


def test_conform_audio_node():
    audio, length, seconds, text, info = nodes_media.BSH3ConformAudio().conform(aud(4.0), 0, 0.5, 0.5, 30.0)
    assert length == 124 and text == "5.17" and audio["waveform"].shape[-1] == round(124 / 24 * 8000)


def test_keyframes_node():
    draft = torch.rand((124, 16, 24, 3))
    out = nodes_media.BSH3KeyframesFromVideo().pick(draft, 0, 2, 6, True, "", 0, 0)
    batch, singles, positions, count = out[0], out[1:7], out[7], out[8]
    assert positions == "0, 34, 68, 102, 123" and count == 5 and batch.shape[0] == 5
    assert torch.equal(singles[1][0], draft[34]) and singles[5] is None
    out = nodes_media.BSH3KeyframesFromVideo().pick(draft, 0, 1, 4, True, "", 64, 32)
    assert out[8] <= 4 and out[0].shape[1:] == (32, 64, 3)
    out = nodes_media.BSH3KeyframesFromVideo().pick(draft, 0, 2, 6, True, "0, 2.5", 0, 0)
    assert out[7] == "0, 68"


def test_motion_spans_node():
    clip = torch.zeros((40, 32, 48, 3))
    for i in range(10, 30):
        clip[i, 8:24, (i * 7) % 36:(i * 7) % 36 + 10] = 1.0
    spans, count, plot, info, passes, slowed = nodes_media.BSH3MotionSpans().detect(clip, "absolute", 0.05, 2.5, 4, 2, 4, 0)
    assert passes == spans and slowed > 0 and "slowed clip" in info          # short span: one pass, same text
    assert count == 1 and spans.split("-")[0] in ("8", "9", "10") and plot.shape[0] == 1
    still = nodes_media.BSH3MotionSpans().detect(torch.zeros((20, 32, 48, 3)), "absolute", 0.05, 2.5, 4, 2, 4, 0)
    assert still[0] == "" and still[1] == 0 and "nothing to repair" in still[3]


def test_pass_spans_node():
    mask = torch.ones((124, 8, 8))
    node = nodes_media.BSH3PassSpans()
    spans, first, count, slowed, info = node.plan(mask, 1, 0, "", 0)
    assert spans == "0-61" and count == 2 and slowed == 62 * 4 + 12 and "pass 2: 62-123" in info and "<- this one" in info.splitlines()[1]
    assert float(first[:62].min()) == 1.0 and float(first[62:].max()) == 0.0       # emptied outside the pass
    second = node.plan(mask, 2, 0, "", 0)
    assert second[0] == "62-123" and float(second[1][:62].max()) == 0.0 and float(second[1][62:].min()) == 1.0
    typed = node.plan(mask, 2, 0, "11-40\n61-90, 101-110", 1)                      # spans typed by hand, counted from 1
    assert typed[0] == "61-90, 101-110" and typed[2] == 2
    assert float(typed[1][60:90].min()) == 1.0 and float(typed[1][90:100].max()) == 0.0 and float(typed[1][100:110].min()) == 1.0
    long = node.plan(mask, 1, 1, "", 0)
    assert long[0] == "0-123" and "over the trained 362" in long[4]
    with pytest.raises(ValueError, match="there are 2 pass"):
        node.plan(mask, 3, 0, "", 0)


def test_develop_node():
    x = torch.full((2, 4, 4, 3), 0.2)
    assert float(nodes_media.BSH3Develop().develop(x, "v3 (default)", 1.0)[0].mean()) > 0.2
    same = nodes_media.BSH3Develop().develop(x, "custom", 1.0, custom_curve="0:0, 100:100")[0]
    assert torch.allclose(same, x, atol=2e-3)
    untouched, info = nodes_media.BSH3Develop().develop(x, "none", 1.0)
    assert untouched is x and "no tone curve" in info and "neutral" in info and "no LUT" in info


def test_develop_node_grades_and_applies_a_lut(tmp_path):
    from bs_minimax_tools import h3_media as M
    x = torch.rand((2, 6, 6, 3), generator=torch.Generator().manual_seed(4)) * 0.6 + 0.2
    node = nodes_media.BSH3Develop()
    warm, info = node.develop(x, "none", 1.0, temperature=0.6, saturation=1.2)
    assert float(warm[..., 0].mean()) > float(x[..., 0].mean()) and float(warm[..., 2].mean()) < float(x[..., 2].mean())
    assert "temperature +0.60" in info and "saturation 1.20" in info
    cube = tmp_path / "invert.cube"
    ident = M.parse_cube(M.identity_cube(5))
    cube.write_text('TITLE "invert"\nLUT_3D_SIZE 5\n' + "\n".join("%f %f %f" % (1 - r, 1 - g, 1 - b) for r, g, b in ident.rows) + "\n")
    inverted, info = node.develop(x, "none", 1.0, lut_path=str(cube))
    assert torch.allclose(inverted, 1.0 - x, atol=1e-4) and "invert.cube" in info and "3D 5x5x5" in info
    half, _ = node.develop(x, "none", 1.0, lut_path=str(cube), lut_strength=0.5)
    assert torch.allclose(half, torch.full_like(x, 0.5), atol=1e-4)
    # order matters once there is a grade: LUT first then exposure is not exposure first then LUT
    after, _ = node.develop(x, "none", 1.0, exposure=1.0, lut_path=str(cube), lut_order="after the grade")
    before, _ = node.develop(x, "none", 1.0, exposure=1.0, lut_path=str(cube), lut_order="before the grade")
    assert float((after - before).abs().max()) > 0.05
    # the list of LUTs is read from the folders, sub-folders included
    (tmp_path / "looks").mkdir()
    (tmp_path / "looks" / "b.cube").write_text(M.identity_cube(2))
    files = nodes_media.lut_files([str(tmp_path)])
    assert list(files) == ["invert.cube", "looks/b.cube"]
    assert nodes_media.resolve_lut("looks/b.cube", "", [str(tmp_path)]) == files["looks/b.cube"]
    assert nodes_media.resolve_lut("none") is None
    with pytest.raises(ValueError) as err:
        nodes_media.resolve_lut("gone.cube", "", [str(tmp_path)])
    assert "no longer in the luts folders" in str(err.value)
    with pytest.raises(ValueError):
        node.develop(x, "none", 1.0, lut_path=str(tmp_path / "missing.cube"))


# ----------------------------------------------------------------------------- references
def chain():
    ref = nodes_refs.BSH3Reference()
    refs, _ = ref.add("voice timbre", 1, "", "auto", "", "reuse 1:1 (fully_copy)", audio=aud())
    refs, _ = ref.add("source video", 0, "", "auto", "", "reuse 1:1 (fully_copy)", refs=refs, video=img(22), audio=aud(0.9))
    refs, _ = ref.add("appearance", 1, "the sailor", "auto", "", "reuse 1:1 (fully_copy)", refs=refs, image=img(2))
    refs, label_map = ref.add("motion", 1, "", "auto", "", "do not send", refs=refs, video=img(22), audio=aud(0.9))
    return refs, label_map


def test_reference_chain_and_wiring():
    refs, label_map = chain()
    assert len(refs) == 5                                       # the 2-picture batch became two references
    images, videos, video_audios, audios = nodes_refs.wire_references(refs)
    assert list(images) == ["ref_image_0", "ref_image_1"] and images["ref_image_1"].shape[0] == 1
    assert list(videos) == ["ref_video_0", "ref_video_1"]
    assert list(video_audios) == ["ref_video_audio_0"]          # the second video's audio was not sent
    assert list(audios) == ["ref_audio_0"]
    assert "ref_video_audio_0 -> <Audio 1>" in label_map and "ref_audio_0 -> <Audio 2>" in label_map
    assert nodes_refs.BSH3LabelMap().show(refs)[1:] == (2, 2, 2)


def test_reference_node_does_not_mutate_the_chain():
    ref = nodes_refs.BSH3Reference()
    first, _ = ref.add("auto", 0, "", "auto", "", "reuse 1:1 (fully_copy)", image=img())
    second, _ = ref.add("auto", 0, "", "auto", "", "reuse 1:1 (fully_copy)", refs=first, image=img())
    assert len(first) == 1 and len(second) == 2


@pytest.mark.parametrize("kwargs, message", [
    (dict(), "connect an image, a video or an audio"),
    (dict(image=img(), video=img(22)), "either an image or a video"),
    (dict(image=img(), audio=aud()), "a picture has no soundtrack"),
])
def test_reference_node_errors(kwargs, message):
    with pytest.raises(ValueError, match=message):
        nodes_refs.BSH3Reference().add("auto", 0, "", "auto", "", "reuse 1:1 (fully_copy)", **kwargs)


def test_reference_node_rejects_wrong_role_and_marker():
    with pytest.raises(ValueError, match="does not fit an image"):
        nodes_refs.BSH3Reference().add("voice timbre", 0, "", "auto", "", "reuse 1:1 (fully_copy)", image=img())
    with pytest.raises(ValueError, match="retention"):
        nodes_refs.BSH3Reference().add("auto", 0, "", "fully_copy", "", "reuse 1:1 (fully_copy)", image=img())


class FakeOutput:
    def __init__(self, *values):
        self.args = values

    @property
    def result(self):
        return self.args


class FakeCore:
    calls = []

    @classmethod
    def execute(cls, clip, prompt, width, height, length, ref_image_size="match", vae=None, audio_vae=None,
                ref_images=None, ref_videos=None, ref_video_audios=None, ref_audios=None):
        cls.calls.append(dict(prompt=prompt, size=(width, height, length), ref_image_size=ref_image_size, vae=vae, audio_vae=audio_vae,
                              images=ref_images, videos=ref_videos, video_audios=ref_video_audios, audios=ref_audios))
        return FakeOutput("COND", {"samples": "LATENT"})


def test_reference_encode_calls_core_with_the_declared_wiring(monkeypatch):
    monkeypatch.setattr(nodes_refs, "_core_reference_node", lambda: FakeCore)
    FakeCore.calls.clear()
    refs, _ = chain()
    prompt, label_map, check = nodes_prompt.BSH3ReferencePrompt().build(
        refs, 124, "Replace the man with <Subject 1>, who moves like <Video 2>.", "", "The same shot with <Subject 1> (S1), the sailor from "
        "<Picture 1> and <Picture 2>, moving as in <Video 2> and speaking in the voice of <Audio 2>.", "The original track <Audio 1>.", "N/A", "auto")
    assert check.startswith("OK"), check
    positive, latent, out_map, info = nodes_refs.BSH3ReferenceEncode().encode("CLIP", prompt, 1344, 768, 124, "max", True, refs=refs, vae="VAE", audio_vae="AVAE")
    call = FakeCore.calls[0]
    assert (positive, latent) == ("COND", {"samples": "LATENT"}) and out_map == label_map
    assert call["size"] == (1344, 768, 124) and call["ref_image_size"] == "max" and (call["vae"], call["audio_vae"]) == ("VAE", "AVAE")
    assert list(call["images"]) == ["ref_image_0", "ref_image_1"] and list(call["video_audios"]) == ["ref_video_audio_0"]
    assert info.startswith("OK")


def test_reference_encode_strict_stops_on_a_dangling_label(monkeypatch):
    monkeypatch.setattr(nodes_refs, "_core_reference_node", lambda: FakeCore)
    refs, _ = nodes_refs.BSH3Reference().add("auto", 1, "the sailor", "auto", "", "reuse 1:1 (fully_copy)", image=img())
    bad = "subject_definitions:\n<Subject 1> is the sailor in <Picture 2>.\n\nsummary:\n[reference generation] x\n\nretention_analysis:\n\ndetailed_description:\n[Shot 1] <Subject 1> walks.\n\noverall_soundscape:\nWind.\n\nnon_diegetic_music:\nN/A"
    with pytest.raises(ValueError, match="<Picture 2> is used but only 1"):
        nodes_refs.BSH3ReferenceEncode().encode("CLIP", bad, 1344, 768, 124, "match", True, refs=refs)
    out = nodes_refs.BSH3ReferenceEncode().encode("CLIP", bad, 1344, 768, 124, "match", False, refs=refs)
    assert "ERROR" in out[3]
    plain = nodes_refs.BSH3ReferenceEncode().encode("CLIP", "a dog runs", 1344, 768, 124, "match", True)
    assert plain[2] == "(no references)"


# ----------------------------------------------------------------------------- prompt
def test_shot_and_dialogue_chain_into_a_base_prompt():
    line, = nodes_prompt.BSH3DialogueLine().build("The middle-aged baker with a calm, slightly raspy voice", 1, "First batch of the morning.",
                                                  "English", "on screen", "places a fresh loaf on the wooden counter", "")
    assert line == ("The middle-aged baker with a calm, slightly raspy voice (S1) places a fresh loaf on the wooden counter and says: "
                    "<d>[English] First batch of the morning.</d>")
    shot = nodes_prompt.BSH3Shot()
    shots, _ = shot.add("A medium-wide shot frames a baker opening the shutters of a small street bakery", 0.0, "the camera cuts to",
                        "push in", "small", "slow", "", dialogue=line)
    shots, preview = shot.add("a close-up of the loaf on the counter", 3.5, "the camera cuts to", "static", "normal", "normal", "", shots=shots)
    assert "[Shot 2] At 00:03.500, the camera cuts to a close-up of the loaf on the counter. The camera holds a static shot." in preview
    prompt, check = nodes_prompt.BSH3BasePrompt().build("fl2va (first + last frame)", 124, "Live-action, cinematic", "", "Shutters scrape.", "N/A", shots=shots)
    first = prompt.split("\n")[0]
    assert first.endswith("Picture 2 (from Shot 2) aligns with the 5.17-second mark of the target video.")
    assert "The camera pushes in with small amplitude at slow speed." in prompt
    assert check.startswith("OK"), check


def test_base_prompt_needs_content_and_flags_late_cuts():
    with pytest.raises(ValueError):
        nodes_prompt.BSH3BasePrompt().build("t2va (text only)", 124, "", "", "", "N/A")
    shot = nodes_prompt.BSH3Shot()
    shots, _ = shot.add("A dog runs", 0.0, "the camera cuts to", "none", "normal", "normal", "")
    shots, _ = shot.add("a cat", 9.0, "the camera cuts to", "none", "normal", "normal", "", shots=shots)
    _, check = nodes_prompt.BSH3BasePrompt().build("t2va (text only)", 124, "", "", "Wind.", "N/A", shots=shots)
    assert "ERROR" in check and "past the clip" in check


def test_task_prompt_node():
    prompt, wiring, check = nodes_prompt.BSH3TaskPrompt().build("character swap", 124, "the man in the grey coat", "a bronze robot", "", "", "",
                                                               "English", "", "", "", "N/A", True, True)
    assert check.startswith("OK"), check
    assert "ref_video_audio_0" in wiring and "Route 1" in wiring
    assert "Replace only the man in the grey coat with <Subject 1>" in prompt


def test_lint_node():
    node = nodes_prompt.BSH3PromptLint()
    prompt, check, ok = node.check("a dog <Picture 3>", 0, 1, -1, -1, False)
    assert not ok and "only 1" in check
    with pytest.raises(ValueError):
        node.check("a dog <Picture 3>", 0, 1, -1, -1, True)
    refs, _ = chain()
    assert node.check("a dog <Picture 2> <Picture 1> <Video 1> <Video 2> <Audio 1> <Audio 2>", 124, -1, -1, -1, False, refs=refs)[2]


def test_llm_brief_node():
    system, user = nodes_prompt.BSH3LLMBrief().build("fl2va", "Una ciclista abre un paraguas", 192, 2)
    assert "Picture 2 (from Shot 2) aligns with the 8.00-second mark" in user and "integrated_multimodal_description" in system
    system, user = nodes_prompt.BSH3LLMBrief().build("ref (six sections)", "x", 124, 1, label_map="ref_image_0 -> <Picture 1>")
    assert "AVAILABLE LABELS" in user and "<Picture 1>" in user


# ----------------------------------------------------------------------------- text shown on the node
def test_nodes_report_text_to_the_ui_and_keep_their_plain_result():
    cls = all_nodes.NODE_CLASS_MAPPINGS["BSH3Plan"]
    assert cls.FUNCTION == "bs_run" and cls.IMPL == "plan" and cls.OUTPUT_NODE is True
    out = getattr(cls(), cls.FUNCTION)(seconds=5.0, aspect="16:9", tier="final (768)", rounding="nearest")
    assert out["result"][:3] == (1344, 768, 124)
    assert out["ui"]["text"] and "124 frames" in out["ui"]["text"][0]
    task = all_nodes.NODE_CLASS_MAPPINGS["BSH3TaskPrompt"]
    assert task.SHOWS == ("check", "wiring", "prompt")
    assert not getattr(all_nodes.NODE_CLASS_MAPPINGS["BSH3ReferenceEncode"], "OUTPUT_NODE", False)
    assert not hasattr(all_nodes.NODE_CLASS_MAPPINGS["BSH3Develop"], "IMPL")


def test_sentences_get_a_period_even_after_a_label():
    prompt, _, check = nodes_prompt.BSH3ReferencePrompt().build(
        nodes_refs.BSH3Reference().add("auto", 1, "the robot", "auto", "", "reuse 1:1 (fully_copy)", image=img())[0],
        124, "<Subject 1> waves.", "", "<Subject 1> waves at <Picture 1>", "Wind.", "N/A", "auto")
    assert "[Shot 1] <Subject 1> waves at <Picture 1>." in prompt
    shots, preview = nodes_prompt.BSH3Shot().add("He says: <d>[English] Hi.</d>", 0.0, "the camera cuts to", "none", "normal", "normal", "")
    assert preview.endswith("</d>")


# ----------------------------------------------------------------------------- how the nodes present themselves
def test_advanced_settings_are_widgets_with_a_default_and_keep_their_place():
    from bs_minimax_tools import _meta
    for name, names in _meta.ADVANCED.items():
        cls = all_nodes.NODE_CLASS_MAPPINGS[name]
        spec = cls.INPUT_TYPES()
        entries = dict(spec.get("required", {}), **spec.get("optional", {}))
        for setting in names:
            assert setting in entries, "%s has no input %s" % (name, setting)
            entry = entries[setting]
            assert _meta.is_widget(entry), "%s.%s is a socket: it cannot be folded away" % (name, setting)
            assert entry[1].get("advanced") is True and "default" in entry[1], "%s.%s" % (name, setting)
        # nothing else is marked, and a node keeps settings in view
        marked = [k for k, v in entries.items() if len(v) > 1 and v[1].get("advanced")]
        assert sorted(marked) == sorted(names)
        assert any(_meta.is_widget(v) and k not in names for k, v in entries.items()) or len(entries) > len(names), name
    # marking does not move anything: the order of the inputs is the one the node declares
    crop = all_nodes.NODE_CLASS_MAPPINGS["BSH3StableCrop"].INPUT_TYPES()
    assert list(crop["required"])[:4] == ["images", "mask", "size", "padding"]
    assert list(crop["optional"]) == ["aspect", "leave_frame", "max_enlarge"]
    assert crop["required"]["size"][1].get("advanced") is None


def test_every_node_has_search_words():
    from bs_minimax_tools import _meta
    assert set(_meta.SEARCH) == set(all_nodes.NODE_CLASS_MAPPINGS)
    for name, cls in all_nodes.NODE_CLASS_MAPPINGS.items():
        words = cls.SEARCH_ALIASES
        assert isinstance(words, list) and len(words) >= 3 and all(w == w.lower().strip() and w for w in words), name
        assert len(set(words)) == len(words), name


# ----------------------------------------------------------------------------- several shots in one text
def test_several_shots_written_in_one_description():
    text = "A wide shot of the harbour at dawn, a sailor coils a rope\nwhile gulls circle.\n3.5: a close-up of his hands on the rope\n00:07: The view switches to the empty quay."
    shots = nodes_prompt.shots_from_text(text)
    assert [(s.cut_time, s.cut_phrase) for s in shots] == [(None, ""), (3.5, "the camera cuts to"), (7.0, "")]
    assert shots[0].body == "A wide shot of the harbour at dawn, a sailor coils a rope while gulls circle."
    prompt, check = nodes_prompt.BSH3BasePrompt().build("t2va (text only)", 245, "Live-action", text, "Waves and gulls.", "N/A")
    assert "[Shot 2] At 00:03.500, the camera cuts to a close-up of his hands on the rope." in prompt
    assert "[Shot 3] At 00:07.000, the view switches to the empty quay." in prompt
    chained = nodes_prompt.BSH3Shot()
    a = chained.add("A wide shot of the harbour at dawn, a sailor coils a rope while gulls circle", 0.0, "the camera cuts to", "none", "normal", "normal", "")[0]
    b = chained.add("a close-up of his hands on the rope", 3.5, "the camera cuts to", "none", "normal", "normal", "", shots=a)[0]
    c = chained.add("The view switches to the empty quay", 7.0, "(already in the description)", "none", "normal", "normal", "", shots=b)[0]
    assert nodes_prompt.BSH3BasePrompt().build("t2va (text only)", 245, "Live-action", "", "Waves and gulls.", "N/A", shots=c)[0] == prompt


def test_one_shot_description_is_unchanged_and_a_leading_time_is_explained():
    one = nodes_prompt.shots_from_text("A woman reads a letter by the window.\nRain taps on the glass")
    assert len(one) == 1 and one[0].body == "A woman reads a letter by the window. Rain taps on the glass."
    import pytest
    with pytest.raises(ValueError, match="first shot, which has no cut time"):
        nodes_prompt.shots_from_text("2: a close-up of the letter")
