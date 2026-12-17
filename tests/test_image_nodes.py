# SPDX-License-Identifier: GPL-3.0-only
"""H3-Image nodes and pixel helpers, with a stand-in for ComfyUI core's conditioning node."""
import pytest

from bs_minimax_tools import h3i_grid as IG
from bs_minimax_tools import nodes as all_nodes
from bs_minimax_tools import nodes_image as N

torch = pytest.importorskip("torch")
from bs_minimax_tools import h3i_media as M  # noqa: E402


def img(n=1, h=64, w=96, value=0.0):
    return torch.full((n, h, w, 3), float(value))


def ramp(h=64, w=96):
    x = torch.linspace(0, 1, w).view(1, 1, w, 1).expand(1, h, w, 3)
    return x.clone()


class FakeCore:
    calls = []

    @classmethod
    def execute(cls, clip, prompt, width, height, vae=None, images=None):
        cls.calls.append(dict(clip=clip, prompt=prompt, width=width, height=height, vae=vae, images=images))
        cond = [[torch.ones((1, 4, 8)), {"pooled_output": torch.ones((1, 8)), "reference_latents": ["kept"]}]]
        return (cond, {"samples": torch.zeros((1, 16, 1, 2, 2))})


@pytest.fixture
def core(monkeypatch):
    FakeCore.calls = []
    monkeypatch.setattr(N, "_core_node", lambda family: FakeCore)
    return FakeCore


# ----------------------------------------------------------------------------- registration
def test_image_nodes_are_registered():
    names = [n for n in all_nodes.NODE_CLASS_MAPPINGS if n.startswith("BSH3Image")]
    assert len(names) == 16
    for name in names:
        cls = all_nodes.NODE_CLASS_MAPPINGS[name]
        assert cls.CATEGORY.startswith("Bone-Studio/MiniMax H3 Image/"), name
        assert all_nodes.NODE_DISPLAY_NAME_MAPPINGS[name].startswith("BS H3 Image "), name


# ----------------------------------------------------------------------------- plan and prepare
def test_plan_node_native_and_custom():
    w, h, mp, aspect, info = N.BSH3ImagePlan().plan("h3-image", "16:9", 0.0, 0, 0)
    assert (w, h, aspect) == (5472, 3072, "16:9") and 15.5 < mp < 16.5 and "6 steps" in info
    w, h, *_ = N.BSH3ImagePlan().plan("h3-image", "1:1", 0.0, 1000, 1000)
    assert (w, h) == (992, 992)


def test_prepare_scales_to_the_target_on_the_grid():
    out, w, h, info = N.BSH3ImagePrepare().prepare(img(1, 1536, 2720), 16.0, "keep", "crop (fill)", True)
    assert (w, h) == (5440, 3072) and tuple(out.shape) == (1, 3072, 5440, 3)
    assert "2720x1536" in info and "5440x3072" in info
    out, w, h, _ = N.BSH3ImagePrepare().prepare(img(1, 700, 1000), 16.0, "keep", "crop (fill)", False)
    assert (w, h) == (992, 704)
    out, w, h, _ = N.BSH3ImagePrepare().prepare(img(1, 512, 512), 1.0, "16:9", "crop (fill)", True)
    assert w % 32 == 0 and h % 32 == 0 and abs(w / h - 16 / 9) < 0.03


# ----------------------------------------------------------------------------- references
def chain():
    ref = N.BSH3ImageReference()
    refs, _ = ref.add("edit base", "the woman", "auto", "", "", "", "full", False, image=img(1, 128, 96))
    refs, label_map = ref.add("garment", "the camel coat", "auto", "", "", "", "light", False, refs=refs, image=img(1, 2048, 4096, 0.5))
    return refs, label_map


def test_reference_chain_numbers_pictures_and_does_not_mutate():
    ref = N.BSH3ImageReference()
    first, _ = ref.add("edit base", "the woman", "auto", "", "", "", "full", False, image=img())
    second, label_map = ref.add("garment", "the coat", "auto", "", "", "", "full", False, refs=first, image=img(2))
    assert len(first) == 1 and len(second) == 3
    assert "<Picture 3>" in label_map and "<Subject 3>" in label_map
    again, pictures = N.BSH3ImageLabelMap().show(second)
    assert pictures == 3 and again == label_map
    assert first[0]["ref"].picture == 0          # reading a chain numbers copies, never the chain itself


def test_reference_inside_the_previous_picture():
    ref = N.BSH3ImageReference()
    refs, _ = ref.add("edit base", "the woman", "auto", "", "", "", "full", False, image=img())
    refs, label_map = ref.add("object", "the dog at her feet", "auto", "", "", "", "full", True, refs=refs)
    assert N.BSH3ImageLabelMap().show(refs)[1] == 1
    assert "<Subject 2>" in label_map and "<Picture 2>" not in label_map
    assert list(N.images_of(refs)) == ["image_1"]


@pytest.mark.parametrize("kwargs, message", [
    (dict(same=False, image=None, refs=None), "connect an image"),
    (dict(same=True, image="img", refs="chain"), "Disconnect the image"),
    (dict(same=True, image=None, refs=None), "needs a reference before it"),
])
def test_reference_errors_say_what_to_do(kwargs, message):
    ref = N.BSH3ImageReference()
    refs = ref.add("edit base", "x", "auto", "", "", "", "full", False, image=img())[0] if kwargs["refs"] else None
    with pytest.raises(ValueError) as err:
        ref.add("object", "the dog", "auto", "", "", "", "full", kwargs["same"], refs=refs, image=img() if kwargs["image"] else None)
    assert message in str(err.value)


def test_encode_wires_pictures_in_order_and_zeroes_the_negative(core):
    refs, _ = chain()
    brief, check, label_map = N.BSH3ImageEditBrief().build(refs, "shows <Subject 1> wearing <Subject 2>", "The coat hangs open.", "", "")
    assert check.startswith("OK")
    model, positive, negative, latent, out_map, info = N.BSH3ImageEncode().encode("CLIP", brief, "h3-image", 0, 0, False, vae="VAE", refs=refs, model="MODEL")
    assert model == "MODEL"                                   # the core backend passes the model through
    call = core.calls[-1]
    assert call["prompt"] == brief and call["vae"] == "VAE" and (call["width"], call["height"]) == (0, 0)
    assert list(call["images"]) == ["image_1", "image_2"]
    assert tuple(call["images"]["image_1"].shape) == (1, 128, 96, 3)
    # 'light' shrinks the second picture to the size the model encodes at its minimum
    assert tuple(call["images"]["image_2"].shape)[1:3] == (1024, 2048)
    assert float(negative[0][0].abs().sum()) == 0.0 and float(positive[0][0].sum()) > 0
    assert out_map == label_map and "tokens" in info and "ClownsharKSampler" in info and "never reuse the seed" in info
    assert latent["samples"].shape[1] == 16


def test_encode_text_to_image_and_strict(core):
    out = N.BSH3ImageEncode().encode("CLIP", "A lighthouse on a cliff at dusk, a 35mm photograph.", "h3-image", 2720, 1536, False)
    assert core.calls[-1]["images"] is None and "text to image" in out[4] and "never reuse the seed" not in out[5]
    with pytest.raises(ValueError) as err:
        N.BSH3ImageEncode().encode("CLIP", "Replace the taxi in <Picture 1> with a van.", "h3-image", 0, 0, True)
    assert "does not match the wiring" in str(err.value)
    refs, _ = chain()
    info = N.BSH3ImageEncode().encode("CLIP", "Dress the woman in <Picture 1> in the coat from <Picture 2>.", "h3-image", 0, 0, True, refs=refs)[5]
    assert "No VAE connected" in info


class FakeKJ:
    calls = []

    @classmethod
    def execute(cls, model, clip, text, strength, width, height, mode):
        cls.calls.append(dict(model=model, clip=clip, text=text, strength=strength, width=width, height=height, mode=mode))

        class Out:
            result = ("PATCHED " + str(model), [[torch.ones((1, 4, 8)), {"pooled_output": torch.ones((1, 8))}]], {"samples": torch.zeros((1, 16, 1, 2, 2))})
        return Out()


def test_encode_through_kj_prompt_weight(monkeypatch):
    FakeKJ.calls = []
    monkeypatch.setattr(N, "_kj_node", lambda: FakeKJ)
    refs, _ = chain()
    prompt = "Dress the woman in <Picture 1> in the (camel coat:1.3) from <Picture 2>."
    model, positive, negative, latent, _, info = N.BSH3ImageEncode().encode("CLIP", prompt, "h3-image", 2496, 3360, False, "KJ Prompt Weight", 1.2, 0.0,
                                                                            vae="VAE", refs=refs, model="MODEL")
    call = FakeKJ.calls[-1]
    assert model == "PATCHED MODEL" and call["strength"] == 1.2 and (call["width"], call["height"]) == (2496, 3360)
    assert call["mode"]["mode"] == "edit" and call["mode"]["vae"] == "VAE"
    assert list(call["mode"]["images"]) == ["image_0", "image_1"]            # KJ's slots start at 0: image_0 is <Picture 1>
    assert tuple(call["mode"]["images"]["image_0"].shape) == (1, 128, 96, 3)
    assert float(negative[0][0].abs().sum()) == 0.0 and "MiniMax H3 Prompt Weight" in info
    # text to image: plain, or with the empty picture for the first part of the sampling
    N.BSH3ImageEncode().encode("CLIP", "A lighthouse at dusk, a 35mm photograph.", "h3-image", 3840, 2176, False, "KJ Prompt Weight", 1.0, 0.0, model="MODEL")
    assert FakeKJ.calls[-1]["mode"] == {"mode": "text only"}
    N.BSH3ImageEncode().encode("CLIP", "A lighthouse at dusk, a 35mm photograph.", "h3-image", 3840, 2176, False, "KJ Prompt Weight", 1.0, 0.25, model="MODEL")
    assert FakeKJ.calls[-1]["mode"] == {"mode": "text with empty image", "start_percent": 0.0, "end_percent": 0.25}
    with pytest.raises(ValueError) as err:
        N.BSH3ImageEncode().encode("CLIP", "A lighthouse.", "h3-image", 0, 0, False, "KJ Prompt Weight", 1.0, 0.0)
    assert "connect the model" in str(err.value)
    with pytest.raises(ValueError):
        N.BSH3ImageEncode().encode("CLIP", "Aspect ratio: 1:1\nRequest: a lighthouse", "p-h3-image", 0, 0, False, "KJ Prompt Weight", 1.0, 0.0, model="MODEL")


# ----------------------------------------------------------------------------- prompt nodes
def test_caption_node():
    prompt, check = N.BSH3ImageCaption().build("a lighthouse keeper pouring tea", "inside a round stone room", "medium shot",
                                               "warm lamp light", "a 35mm colour photograph", "", "", "", True)
    assert prompt.startswith("A lighthouse keeper") and prompt.endswith("letters or numbers.") and check.startswith("OK")
    with_text, _ = N.BSH3ImageCaption().build("a poster", "", "", "", "", "", "OPEN LATE | across the top", "", True)
    assert '"OPEN LATE"' in with_text and "contains no text" not in with_text
    with pytest.raises(ValueError):
        N.BSH3ImageCaption().build(" ", "", "", "", "", "", "", "", True)


def test_edit_brief_node_needs_refs_and_an_overview():
    refs, _ = chain()
    with pytest.raises(ValueError):
        N.BSH3ImageEditBrief().build([], "shows x", "", "", "")
    with pytest.raises(ValueError):
        N.BSH3ImageEditBrief().build(refs, " ", "", "", "")


def test_task_prompt_node_gives_both_forms():
    node = N.BSH3ImageTaskPrompt()
    prompt, wiring, check, brief, instruction = node.build("replace object", "brief", "the yellow taxi", "a red van", "", "", "", "")
    assert prompt == brief and "red van" in brief and check.startswith("OK") and "picture_1 = <Picture 1>" in wiring
    prompt, *_ = node.build("replace object", "instruction", "the yellow taxi", "a red van", "", "", "", "")
    assert prompt == instruction and prompt.startswith("Replace the yellow taxi")
    spec = node.INPUT_TYPES()["required"]
    assert len(spec["task"][0]) == 28


def test_lint_and_llm_and_parse_nodes():
    check, ok, same = N.BSH3ImagePromptLint().lint("Replace the taxi in <Picture 2> with a van.", 1, "h3-image", 0, 0)
    assert not ok and "<Picture 2>" in check and same.startswith("Replace")
    assert N.BSH3ImagePromptLint().lint("Replace the taxi in <Picture 1> with a van.", -1, "h3-image", 0, 0)[1]
    system, user = N.BSH3ImageLLMBrief().brief("edit instruction", "cambia el taxi por una furgoneta", "", "")
    assert system and "furgoneta" in user
    with pytest.raises(ValueError):
        N.BSH3ImageLLMBrief().brief("text to image", "", "", "")
    prompt, aspect, w, h, info = N.BSH3ImageParseEnhanced().parse('```json\n{"expanded_caption": "A red van.", "aspect_ratio": "16:9"}\n```', 16.0, "1:1")
    assert (prompt, aspect, w, h) == ("A red van.", "16:9", 5472, 3072)
    prompt, aspect, w, h, info = N.BSH3ImageParseEnhanced().parse("A red van at the kerb.", 4.0, "1:1")
    assert prompt == "A red van at the kerb." and aspect == "1:1" and w == h
    with pytest.raises(ValueError):
        N.BSH3ImageParseEnhanced().parse("   ", 4.0, "1:1")


# ----------------------------------------------------------------------------- tools
def test_split_grid_node():
    sheet = torch.zeros((1, 200, 200, 3))
    sheet[:, :100, 100:] = 0.25
    sheet[:, 100:, :100] = 0.5
    sheet[:, 100:, 100:] = 0.75
    panels, count, w, h = N.BSH3ImageSplitGrid().split(sheet, 2, 2, 0.05)
    assert count == 4 and tuple(panels.shape) == (4, h, w, 3) and w == h
    assert [round(float(p.mean()), 2) for p in panels] == [0.0, 0.25, 0.5, 0.75]


def test_crop_and_paste_back_leave_the_rest_untouched():
    picture = ramp(256, 384)
    crop, crop_mask, region, w, h, info = N.BSH3ImageCropRegion().crop(picture, 100, 60, 96, 64, 1.25, "free", 0.0)
    assert tuple(crop.shape) == (1, h, w, 3) and tuple(crop_mask.shape) == (1, h, w) and "region" in info
    edited = torch.ones_like(crop)
    (out,) = N.BSH3ImagePasteBack().paste(picture, edited, region, 8)
    assert out.shape == picture.shape
    outside = torch.ones((256, 384), dtype=torch.bool)
    outside[region.y:region.y + region.h, region.x:region.x + region.w] = False
    assert torch.equal(out[0][outside], picture[0][outside])
    cy, cx = region.y + region.h // 2, region.x + region.w // 2
    assert float(out[0, cy, cx, 0]) == pytest.approx(1.0)


def test_paste_back_takes_the_pictures_mask_or_the_crops_own():
    picture = ramp(256, 384)
    crop, crop_mask, region, w, h, info = N.BSH3ImageCropRegion().crop(picture, 100, 60, 96, 64, 2.0, "free", 0.0)
    edited = torch.ones_like(crop)
    whole = torch.zeros((1, 256, 384))
    whole[:, region.y:region.y + region.h, region.x:region.x + region.w // 2] = 1.0            # left half of the region, as the picture's mask
    half = torch.zeros((1, h, w))
    half[:, :, :w // 2] = 1.0                                                                  # the same half, as the crop's own mask
    (a,) = N.BSH3ImagePasteBack().paste(picture, edited, region, 0, whole)
    (b,) = N.BSH3ImagePasteBack().paste(picture, edited, region, 0, half)
    cy = region.y + region.h // 2
    for out in (a, b):
        assert float(out[0, cy, region.x + region.w // 4, 0]) == pytest.approx(1.0)
        assert torch.equal(out[0, cy, region.x + 3 * region.w // 4], picture[0, cy, region.x + 3 * region.w // 4])
    with pytest.raises(ValueError):
        N.BSH3ImagePasteBack().paste(picture, edited, region, 0, torch.zeros((1, 50, 300)))


def _texture(height, width, seed=3):
    g = torch.Generator().manual_seed(seed)
    small = torch.rand((1, 3, height // 8, width // 8), generator=g)
    return torch.nn.functional.interpolate(small, size=(height, width), mode="bicubic", align_corners=False).clamp(0, 1).movedim(1, -1)


def test_register_crop_undoes_the_drift_of_an_edit():
    from bs_minimax_tools import h3i_media as M
    reference = _texture(384, 640)
    moved, _grid = M._scale_shift_warp(reference.movedim(-1, 1), 0.985, 0.985, 0.012, -0.008, mode="bicubic")     # 1.5 % larger and a few pixels off
    moved = moved.movedim(1, -1).clone()
    moved[:, 150:230, 260:400, :] = 0.5                                                                     # and the edit itself: a patch that changed
    (sx, sy, tx, ty), share, before, after = M.estimate_scale_shift(moved, reference)
    assert sx == pytest.approx(1.0 / 0.985, abs=0.002) and sy == pytest.approx(1.0 / 0.985, abs=0.002) and after < before / 3
    out, info = M.register_crop(moved, reference)
    assert info["applied"] and out.shape == moved.shape and info["scale_x"] == pytest.approx(1.0152, abs=0.002)
    keep = torch.ones((384, 640), dtype=torch.bool)
    keep[130:250, 240:420] = False
    before = float((moved[0] - reference[0]).abs().mean(dim=-1)[keep].mean())
    after = float((out[0] - reference[0]).abs().mean(dim=-1)[keep].mean())
    assert after < before / 4
    (node_out, text) = N.BSH3ImageRegisterCrop().register(moved, reference, 0.05)
    assert torch.equal(node_out, out) and "corrected" in text
    (untouched, text) = N.BSH3ImageRegisterCrop().register(moved, reference, 0.0)
    assert untouched is moved and "switched off" in text


def test_register_crop_leaves_alone_what_it_should_not_touch():
    from bs_minimax_tools import h3i_media as M
    reference = _texture(384, 640, seed=1)
    same, info = M.register_crop(reference.clone(), reference)                       # already in place: not resampled
    assert not info["applied"] and info["why"] == "already in place" and torch.equal(same, reference)
    far, _grid = M._scale_shift_warp(reference.movedim(-1, 1), 0.97, 0.97, 0.0, 0.0, mode="bicubic")
    far = far.movedim(1, -1)
    out, info = M.register_crop(far, reference, max_change=0.01)                     # 3 % is more than the 1 % allowed here
    assert not info["applied"] and info["why"] == "beyond max_change" and torch.equal(out, far)
    (out, text) = N.BSH3ImageRegisterCrop().register(far, reference, 0.01)
    assert out is far and "not corrected" in text


def test_crop_follows_a_mask_and_works_at_a_larger_size():
    picture = ramp(512, 512)
    mask = torch.zeros((1, 512, 512))
    mask[:, 200:260, 300:380] = 1.0
    crop, crop_mask, region, w, h, _ = N.BSH3ImageCropRegion().crop(picture, 0, 0, 16, 16, 1.5, "free", 1.0, mask=mask)
    assert region.x <= 300 and region.x + region.w >= 380 and region.y <= 200 and region.y + region.h >= 260
    assert w % 32 == 0 and h % 32 == 0 and w * h > region.w * region.h
    assert float(crop_mask.max()) == pytest.approx(1.0) and float(crop_mask.min()) == 0.0
    with pytest.raises(ValueError):
        N.BSH3ImageCropRegion().crop(picture, 0, 0, 16, 16, 1.5, "free", 1.0, mask=torch.zeros((1, 512, 512)))


def test_inpaint_mask_snaps_outwards_to_the_latent_grid():
    mask = torch.zeros((1, 128, 128))
    mask[:, 40:50, 40:50] = 1.0
    hard, soft, info = N.BSH3ImageInpaintMask().make(mask, 4, 8, 16)
    x, y, w, h = M.mask_bbox(hard)
    assert x % 16 == 0 and y % 16 == 0 and w % 16 == 0 and h % 16 == 0
    assert x <= 36 and y <= 36 and x + w >= 54 and y + h >= 54
    assert set(torch.unique(hard).tolist()) <= {0.0, 1.0}
    assert 0.0 < float(soft.mean()) < 1.0 and "repaint area" in info
    assert "empty" in N.BSH3ImageInpaintMask().make(torch.zeros((1, 64, 64)), 4, 8, 16)[2]


def test_zero_conditioning_keeps_the_structure():
    cond = [[torch.ones((1, 4, 8)), {"pooled_output": torch.ones((1, 8)), "reference_latents": ["kept"]}]]
    out = M.zero_conditioning(cond)
    assert float(out[0][0].sum()) == 0.0 and float(cond[0][0].sum()) > 0
    assert float(out[0][1]["pooled_output"].sum()) == 0.0


def test_prepare_then_budget_matches_the_plan():
    out, w, h, _ = N.BSH3ImagePrepare().prepare(img(1, 768, 1344), 4.0, "keep", "crop (fill)", True)
    assert IG.tokens(w, h) == (w // 32) * (h // 32)
