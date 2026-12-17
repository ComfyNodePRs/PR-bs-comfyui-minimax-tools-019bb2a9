# SPDX-License-Identifier: GPL-3.0-only
"""The steady crop: path helpers in plain Python, crop and paste on small CPU tensors."""
import math

import pytest

from bs_minimax_tools import h3_track as T
from bs_minimax_tools import lanczos

torch = pytest.importorskip("torch")
from bs_minimax_tools import nodes_track  # noqa: E402


def _texture(n=1, h=96, w=128, seed=3):
    """A smooth, non-repeating picture: sums of low-frequency waves, different on every channel."""
    g = torch.Generator().manual_seed(seed)
    ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    out = torch.zeros((n, h, w, 3))
    for c in range(3):
        acc = torch.zeros((h, w))
        for _ in range(4):
            fx, fy, ph = (torch.rand(3, generator=g) * torch.tensor([0.18, 0.18, 6.28])).tolist()
            acc += torch.sin(xs * fx + ys * fy + ph)
        out[..., c] = 0.5 + acc / 10.0
    return out


def _box_mask(n, h, w, boxes):
    m = torch.zeros((n, h, w))
    for i, b in enumerate(boxes):
        if b is not None:
            m[i, int(b[1]):int(b[3]), int(b[0]):int(b[2])] = 1.0
    return m


# ----------------------------------------------------------------------------- the path
def test_fill_gaps():
    assert T.fill_gaps([None, 1, None, None, 4, None]) == [1.0, 1.0, 2.0, 3.0, 4.0, 4.0]
    assert T.fill_gaps([5]) == [5.0]
    with pytest.raises(ValueError, match="nothing to follow"):
        T.fill_gaps([None, None])


def test_smooth_series_keeps_a_steady_move_and_removes_trembling():
    ramp = [2.0 * i for i in range(40)]
    assert T.smooth_series(ramp, 0) == ramp
    assert max(abs(a - b) for a, b in zip(T.smooth_series(ramp, 5.0), ramp)) < 1e-6          # no lag, not even at the ends
    assert T.smooth_series([3.0] * 10, 4.0) == pytest.approx([3.0] * 10)
    shaky = [v + (1.5 if i % 2 else -1.5) for i, v in enumerate(ramp)]
    smooth = T.smooth_series(shaky, 5.0)
    assert max(abs(a - b) for a, b in zip(smooth[6:-6], ramp[6:-6])) < 0.1
    assert T.smooth_series([1.0], 5.0) == [1.0]


def test_plan_path_fixed_size_stays_inside_the_frame():
    boxes = [(40 + 2 * i + (2 if i % 2 else -2), 30, 60 + 2 * i + (2 if i % 2 else -2), 54) for i in range(30)]
    boxes[10] = None
    path = T.plan_path(boxes, 320, 180, padding=2.0, smooth=4.0)
    sides = {round(p[2], 6) for p in path}
    assert sides == {48.0}                                              # longest side 24 x padding 2
    steps = [b[0] - a[0] for a, b in zip(path, path[1:])]
    assert max(steps[6:-6]) - min(steps[6:-6]) < 0.2                    # the window travels at an even pace
    for cx, cy, side in path:
        assert side / 2 - 1e-6 <= cx <= 320 - side / 2 + 1e-6 and side / 2 - 1e-6 <= cy <= 180 - side / 2 + 1e-6
    rep = T.path_report(boxes, path)
    assert rep["found"] == 29 and rep["frames"] == 30 and rep["jitter"] > 1.0
    # a subject in the corner: the window is pushed back inside, and never larger than the short edge
    corner = T.plan_path([(0, 0, 20, 20)] * 4, 100, 60, padding=6.0)
    assert corner[0] == (30.0, 30.0, 60.0)


def test_plan_path_follow_mode_and_offsets():
    grow = [(50 - i, 50 - i, 70 + i, 70 + i) for i in range(20)]
    fixed = T.plan_path(grow, 400, 400, padding=1.5, smooth=2.0)
    follow = T.plan_path(grow, 400, 400, padding=1.5, smooth=2.0, scale=T.SCALE_FOLLOW)
    assert len({round(p[2], 4) for p in fixed}) == 1 and follow[-1][2] > follow[0][2] * 1.5
    assert fixed[0][2] == pytest.approx(max(p[2] for p in follow), rel=0.05)
    up = T.plan_path([(100, 100, 140, 140)] * 3, 400, 400, padding=1.5, offset_y=-0.25, offset_x=0.5)
    assert up[0][:2] == pytest.approx((140.0, 110.0))
    assert T.native_size(fixed) % 32 == 0 and T.native_size(fixed) >= fixed[0][2]
    assert T.native_size([(0, 0, 64.0)]) == 64 and T.native_size([(0, 0, 64.5)]) == 96


# ----------------------------------------------------------------------------- pixels
def test_mask_boxes():
    m = _box_mask(3, 40, 60, [(10, 5, 30, 25), None, (0, 0, 60, 40)])
    assert T.mask_boxes(m) == [(10.0, 5.0, 30.0, 25.0), None, (0.0, 0.0, 60.0, 40.0)]
    noisy = _box_mask(1, 80, 120, [(40, 20, 70, 60)])
    noisy[0, 75, 5] = 1.0                                                      # a loose pixel far away
    noisy[0, 2:8, 100:106] = 1.0                                               # and a small second blob
    assert T.mask_boxes(noisy) == [(40.0, 20.0, 70.0, 60.0)]
    assert T._per_frame([(1, 2, 3, 4)], 3) == [(1, 2, 3, 4)] * 3
    assert T._per_frame([1, 2], 4) == [1, 2, 2, 2]


def test_crop_at_native_scale_returns_the_pixels_themselves():
    img = _texture(2)
    path = [(48.0, 40.0, 32.0), (60.0, 50.0, 32.0)]
    crop = T.crop_frames(img, path, 32)
    assert crop.shape == (2, 32, 32, 3)
    assert torch.allclose(crop[0], img[0, 24:56, 32:64], atol=1e-5) and torch.allclose(crop[1], img[1, 34:66, 44:76], atol=1e-5)
    m = _box_mask(1, 96, 128, [(40, 30, 56, 50)])
    cm = T.crop_mask(m, path, 32)
    assert cm.shape == (2, 32, 32) and torch.allclose(cm[0], m[0, 24:56, 32:64])


def test_round_trip_lands_on_the_original_pixels():
    img = _texture(3)
    path = [(50.3, 41.7, 40.0), (53.1, 43.2, 40.0), (56.8, 44.9, 40.0)]        # sub-pixel windows
    crop = T.crop_frames(img, path, 96)                                        # enlarged x2.4
    back, alpha = T.stitch_frames(torch.zeros_like(img), crop, path)
    inner = alpha > 0.999
    assert int(inner.sum()) > 3 * 36 * 36
    assert float((back - img).abs()[inner].max()) < 0.01                       # the window returns where it was
    assert float(back[alpha == 0].abs().max()) == 0.0                          # and nothing else is touched
    small = T.crop_frames(img, path, 32)                                       # reduced: still the same place
    back2, alpha2 = T.stitch_frames(torch.zeros_like(img), small, path)
    assert float((back2 - img).abs()[alpha2 > 0.999].mean()) < 0.01


def test_stitch_pastes_only_through_the_mask_and_fades_the_border():
    img = torch.zeros((1, 64, 64, 3))
    path = [(32.0, 32.0, 32.0)]
    white = torch.ones((1, 64, 64, 3))
    mask = torch.zeros((1, 64, 64))
    mask[:, 16:48, 16:48] = 1.0                                               # the middle of the crop
    out, alpha = T.stitch_frames(img, white, path, mask)
    assert float(out[0, 32, 32, 0]) == pytest.approx(1.0, abs=1e-4) and float(out[0, 18, 18, 0]) == 0.0
    assert float(alpha[0, 32, 32]) == pytest.approx(1.0, abs=1e-4) and float(alpha[0, 10, 10]) == 0.0
    faded, a2 = T.stitch_frames(img, white, path, None, border=16)
    assert float(a2[0, 16, 32]) < 0.05 and float(a2[0, 32, 32]) == pytest.approx(1.0, abs=1e-3)
    assert 0.2 < float(a2[0, 20, 32]) < 0.8
    with pytest.raises(ValueError, match="same clip"):
        T.stitch_frames(img, torch.ones((2, 8, 8, 3)), path)


def test_shape_mask_feathers_outwards():
    m = torch.zeros((5, 80, 80))
    m[:, 30:50, 30:50] = 1.0
    grown = T.shape_mask(m, expand=4)
    assert float(grown[0, 40, 26]) == 1.0 and float(grown[0, 40, 25]) == 0.0 and float(grown[0, 26, 26]) == 0.0      # round corners, not a box
    assert float(T.shape_mask(m, expand=-2).sum()) == 5 * 16 * 16
    soft = T.shape_mask(m, feather=8)
    assert float(soft[0, 40, 30]) > 0.95 and float(soft[0, 40, 40]) > 0.99          # the mask itself stays solid, edge included
    assert 0.3 < float(soft[0, 40, 22]) < 0.7                                        # half way out at the feather distance
    assert float(soft[0, 40, 10]) < 0.02 and float(soft[0, 2, 2]) == 0.0             # and gone well beyond it
    row = soft[0, 40, :31]
    assert bool((row[1:] >= row[:-1] - 1e-6).all())                                  # one even ramp, no step
    wide = T.shape_mask(m, expand=8, feather=40)                                     # worked at a reduced size
    assert wide.shape == m.shape and float(wide[0, 40, 40]) > 0.99 and float(wide[0, 40, 26]) > 0.9
    blink = m.clone()
    blink[2] = 0.0                                                                   # the mask drops out for one frame
    held = T.shape_mask(blink, time_smooth=2)
    assert float(held[2, 40, 40]) == pytest.approx(0.8) and held.shape == m.shape
    assert torch.equal(T.shape_mask(m), m)


def test_edge_fade_and_track_scaling():
    fade = T.edge_fade(64, 8)
    assert float(fade[32, 32]) == 1.0 and float(fade[0, 32]) < 0.02 and float(T.edge_fade(8, 0).min()) == 1.0
    track = T.make_track([(100.0, 50.0, 40.0)], 200, 100, 64)
    assert T.path_for(track, 200, 100) == [(100.0, 50.0, 40.0)]
    assert T.path_for(track, 400, 200) == [(200.0, 100.0, 80.0)]
    with pytest.raises(ValueError, match="different proportions"):
        T.path_for(track, 400, 300)


# ----------------------------------------------------------------------------- what it is for
def _shot(n=24, h=120, w=200, jitter=3.0):
    """A textured square that crosses the frame at an even pace, with a mask whose position trembles like a detector's."""
    frames = torch.full((n, h, w, 3), 0.2)
    tex = _texture(1, 24, 24)[0]
    boxes = []
    for i in range(n):
        x = 30 + 4 * i
        frames[i, 48:72, x:x + 24] = tex
        d = int(round(jitter * (1 if i % 2 else -1)))
        boxes.append((x + d, 48 - d, x + 24 + d, 72 - d))
    return frames, _box_mask(n, h, w, boxes)


def _subject_x(crop):
    """Horizontal centre of the textured square inside each crop."""
    on = ((crop - 0.2).abs().sum(-1) > 0.05).float()
    xs = torch.arange(crop.shape[2], dtype=torch.float32)
    return [(float((on[i].sum(0) * xs).sum() / on[i].sum())) for i in range(crop.shape[0])]


def test_the_subject_sits_still_in_the_crop():
    frames, mask = _shot()
    raw = T.crop_frames(frames, T.plan_path(T.mask_boxes(mask), 200, 120, 2.0, smooth=0.0), 96)
    steady = T.crop_frames(frames, T.plan_path(T.mask_boxes(mask), 200, 120, 2.0, smooth=5.0), 96)
    shake = lambda xs: max(abs(b - a) for a, b in zip(xs[4:-4], xs[5:-3]))      # noqa: E731
    assert shake(_subject_x(raw)) > 8.0                                         # the detector's trembling, enlarged x2
    assert shake(_subject_x(steady)) < 1.0                                      # gone: the square holds its place


def _bobbing_shot(n=32, h=120, w=200):
    """The same square, now also bouncing up and down every 8 frames: motion too quick for a smoothed path to follow."""
    frames = torch.full((n, h, w, 3), 0.2)
    tex = _texture(1, 24, 24)[0]
    boxes = []
    for i in range(n):
        x, y = 30 + 3 * i, 48 + int(round(5 * math.sin(2 * math.pi * i / 8)))
        frames[i, y:y + 24, x:x + 24] = tex
        d = 2 if i % 2 else -2
        boxes.append((x + d, y - d, x + 24 + d, y + 24 - d))                 # and a mask that trembles on top of it
    return frames, _box_mask(n, h, w, boxes)


def _subject_y(crop):
    on = ((crop - 0.2).abs().sum(-1) > 0.05).float()
    ys = torch.arange(crop.shape[1], dtype=torch.float32)
    return [(float((on[i].sum(1) * ys).sum() / on[i].sum())) for i in range(crop.shape[0])]


def test_lock_holds_a_bouncing_subject_still():
    frames, mask = _bobbing_shot()
    plain = T.plan_path(T.mask_boxes(mask), 200, 120, 2.0, smooth=5.0)
    locked = T.lock_path(frames, mask, plain, 5.0, work=96)
    spread = lambda v: max(v[5:-5]) - min(v[5:-5])                              # noqa: E731
    loose, held = T.crop_frames(frames, plain, 96), T.crop_frames(frames, locked, 96)
    assert spread(_subject_y(loose)) > 12.0                                     # the bounce is all in the crop (x2)
    assert spread(_subject_y(held)) < 1.5                                       # locked: it holds its height
    assert spread([b - a for a, b in zip(_subject_x(held), _subject_x(held)[1:])]) < 1.0
    assert all(a[2] == b[2] for a, b in zip(plain, locked))                     # the windows keep their size
    assert T.lock_path(frames, mask, plain, 0.0) == plain                       # nothing to lock onto without smoothing
    picture = _texture(1, 120, 120)
    everywhere = torch.ones((2, 120, 120))
    assert T.residual_shifts(picture.repeat(2, 1, 1, 1), everywhere) == [pytest.approx((0.0, 0.0), abs=1e-3)]
    moved = torch.cat((picture, torch.roll(picture, shifts=(3, 2), dims=(1, 2))))                # 2 px right, 3 px down
    dx, dy = T.residual_shifts(moved, everywhere)[0]
    assert dx * 120 == pytest.approx(2.0, abs=0.3) and dy * 120 == pytest.approx(3.0, abs=0.3)


def test_stable_crop_and_stitch_nodes_round_trip():
    frames, mask = _shot()
    crop, crop_mask, track, window, size, tall, grew, info = nodes_track.BSH3StableCrop().crop(frames, mask, 96, 2.0, 5.0, T.SCALE_FIXED, False, 0, 0, 0.0, 0.0)
    assert crop.shape == (24, 96, 96, 3) and crop_mask.shape == (24, 96, 96) and size == 96 and tall == 96 and grew == pytest.approx(2.0)
    assert "trembling removed" in info and "24 frames" in info and "enlarged with Lanczos" in info and "upscale model" not in info
    assert window.shape == (24, 120, 200) and float(window[12].sum()) == pytest.approx(48 * 48, rel=0.05)      # the square, drawn on the shot
    assert float(window[12, 60, int(track["path"][12][0])]) == 1.0 and float(window[12, 5, 5]) == 0.0
    soft = nodes_track.BSH3StableCrop().crop(frames, mask, 96, 2.0, 5.0, T.SCALE_FIXED, True, 4, 8, 0.0, 0.0)[1]
    assert float(soft.max()) == pytest.approx(1.0) and 0.0 < float(soft[12, 48, 14]) < 1.0 and float((soft > 0).sum()) > float((crop_mask > 0).sum())
    refined = (crop * 0.5 + 0.5).clamp(0, 1)                                    # any change made inside the crop
    out, paste = nodes_track.BSH3StableStitch().stitch(frames, refined, track, 4, 4, 1, 8)
    assert out.shape == frames.shape and paste.shape == (24, 120, 200)
    i, x = 12, 30 + 4 * 12
    assert float((out[i, 54:66, x + 6:x + 18] - (frames[i, 54:66, x + 6:x + 18] * 0.5 + 0.5)).abs().max()) < 0.05
    assert torch.equal(out[i, :20], frames[i, :20])                             # far from the subject nothing changes
    # the same crop pasted on the shot enlarged x2, with a mask of our own
    big = torch.nn.functional.interpolate(frames.movedim(-1, 1), scale_factor=2, mode="bilinear").movedim(1, -1)
    out2, _ = nodes_track.BSH3StableStitch().stitch(big, refined, track, 0, 2, 0, 4, mask=torch.ones((1, 48, 48)))
    assert out2.shape == big.shape and float(out2[i, 120, 2 * x + 24, 0]) != float(big[i, 120, 2 * x + 24, 0])
    native = nodes_track.BSH3StableCrop().crop(frames, mask, 0, 2.0, 5.0, T.SCALE_FIXED, False, 0, 0, 0.0, 0.0)
    assert native[4] == 64 and native[5] == 64 and native[0].shape[1] == 64 and native[6] == pytest.approx(64 / 48)


def test_stable_nodes_explain_wrong_inputs():
    frames, mask = _shot(n=6)
    with pytest.raises(ValueError, match="same frames"):
        nodes_track.BSH3StableCrop().crop(frames, torch.zeros((6, 10, 10)), 96, 2.0, 5.0, T.SCALE_FIXED, False, 16, 32, 0.0, 0.0)
    with pytest.raises(ValueError, match="nothing to follow"):
        nodes_track.BSH3StableCrop().crop(frames, torch.zeros((6, 120, 200)), 96, 2.0, 5.0, T.SCALE_FIXED, False, 16, 32, 0.0, 0.0)
    crop, _, track, *_ = nodes_track.BSH3StableCrop().crop(frames, mask, 96, 2.0, 5.0, T.SCALE_FIXED, False, 0, 0, 0.0, 0.0)
    with pytest.raises(ValueError, match="proportions"):
        nodes_track.BSH3StableStitch().stitch(frames, torch.zeros((6, 64, 96, 3)), track, 0, 0, 0, 0)
    assert math.isclose(track["path"][0][2], 48.0)


def test_the_crop_is_enlarged_with_lanczos():
    """The enlargement is the Lanczos resize of the frame's own pixels, the one PIL makes: plain interpolation, no upscale model."""
    Image = pytest.importorskip("PIL.Image")
    import numpy as np

    img = _texture(1)                                                          # 128 x 96
    big = T.crop_frames(img, [(64.0, 48.0, 128.0)], (256, 192), aspect=(1.0, 0.75))      # the whole frame, x2
    small = lanczos.resize(img.movedim(-1, 1), 64, 48).movedim(1, -1)                # and halved: the kernel widens
    for ours, size in ((big, (256, 192)), (small, (64, 48))):
        ref = np.stack([np.asarray(Image.fromarray(img[0, ..., c].numpy().astype(np.float32), mode="F").resize(size, Image.LANCZOS)) for c in range(3)], -1)
        m = 8 if size[0] > 128 else 4                                          # the edge is mirrored here, cut short there
        assert float((ours[0].clamp(0, 1) - torch.from_numpy(ref).clamp(0, 1)).abs()[m:-m, m:-m].max()) < 2e-4
    assert float(big.min()) >= 0.0 and float(big.max()) <= 1.0
    moved = T.crop_frames(img, [(64.25, 48.5, 40.0)], 96)                      # a sub-pixel window: one resampling, not two
    again = T.crop_frames(img, [(64.25, 48.5, 40.0)], 96)
    assert torch.equal(moved, again) and moved.shape == (1, 96, 96, 3)


def test_stable_crop_enlarges_with_lanczos_and_never_with_a_model():
    frames, mask = _shot()
    node = nodes_track.BSH3StableCrop()
    assert "upscale_model" not in node.INPUT_TYPES()["optional"] and "upscale_model" not in node.INPUT_TYPES()["required"]
    own = node.crop(frames, mask, 0, 2.0, 5.0, T.SCALE_FIXED, False, 0, 0, 0.0, 0.0)
    native = own[4]
    assert "native size" in own[7] and "Lanczos" not in own[7]
    crop, crop_mask, track, _, size, _, grew, info = node.crop(frames, mask, native * 3, 2.0, 5.0, T.SCALE_FIXED, False, 0, 0, 0.0, 0.0)
    assert size == native * 3 and tuple(crop.shape[1:3]) == (size, size) and tuple(crop_mask.shape[-2:]) == (size, size)
    assert track["size"] == size and "enlarged with Lanczos" in info and "upscale model" not in info
    assert torch.equal(crop, T.crop_frames(frames, track["path"], size))        # the window's own pixels through one Lanczos read
    assert float(crop.min()) >= 0.0 and float(crop.max()) <= 1.0
    # a workflow from before, with a model still wired: the same crop, and the info says the model is left out
    old = node.crop(frames, mask, native * 3, 2.0, 5.0, T.SCALE_FIXED, False, 0, 0, 0.0, 0.0, upscale_model=object())
    assert torch.equal(old[0], crop) and "not used any more" in old[7]


def _wide_shot(n=16, w=320, h=180):
    """A wide bright plate (a sign) that drifts to the right on a textured ground."""
    g = torch.Generator().manual_seed(5)
    ground = torch.rand((1, h, w, 3), generator=g) * 0.25
    frames, mask = ground.repeat(n, 1, 1, 1).clone(), torch.zeros((n, h, w))
    for i in range(n):
        x = 60 + 6 * i
        frames[i, 70:100, x:x + 80] = torch.tensor([0.9, 0.8, 0.2])
        mask[i, 70:100, x:x + 80] = 1.0
    return frames, mask

def test_window_shapes():
    assert T.aspect_factors(16 / 9) == pytest.approx((1.0, 9 / 16)) and T.aspect_factors(0.5) == pytest.approx((0.5, 1.0))
    assert T.crop_dims(1024, 16 / 9) == (1024, 576) and T.crop_dims(1024, 9 / 16) == (576, 1024) and T.crop_dims(1000, 1.0) == (992, 992)
    assert T.pick_aspect([(0, 0, 80, 30), None, (0, 0, 84, 30)]) == "21:9" and T.pick_aspect([(0, 0, 30, 62)]) == "9:16"
    assert T.pick_aspect([None]) == "1:1"
    boxes = [(100.0, 70.0, 180.0, 100.0)] * 8
    path, dims, shape = T.plan_window(boxes, 320, 180, 256, 16 / 9, padding=1.5, smooth=0.0)
    assert dims == (256, 160) and shape == pytest.approx((1.0, 160 / 256))            # the crop's own proportions, so nothing is stretched
    assert path[0][2] == pytest.approx(120.0)                                         # 80 px wide x 1.5: the width fills the window first
    tall, tdims, tshape = T.plan_window([(100.0, 20.0, 130.0, 140.0)] * 8, 320, 180, 256, 9 / 16, padding=2.0, smooth=0.0)
    assert tdims == (160, 256) and tall[0][2] == pytest.approx(180.0)                 # capped: the frame is only 180 px high
    assert tall[0][1] == pytest.approx(90.0)                                          # and held inside it


def test_stable_crop_with_a_wide_window_round_trip():
    frames, mask = _wide_shot()
    node = nodes_track.BSH3StableCrop()
    crop, crop_mask, track, window, width, height, grew, info = node.crop(frames, mask, 256, 1.5, 3.0, T.SCALE_FIXED, False, 0, 0, 0.0, 0.0, aspect="16:9")
    assert (width, height) == (256, 160) and crop.shape == (16, 160, 256, 3) and crop_mask.shape == (16, 160, 256)
    assert track["crop"] == (256, 160) and track["size"] == 256 and "256 x 160 crop" in info
    side = track["path"][8][2]
    assert float(window[8].sum()) == pytest.approx(side * side * 160 / 256, rel=0.05)          # the window drawn on the shot is wide, not square
    # the sign sits centred in the crop on every frame and keeps its proportions (80 x 30 px in the shot)
    cols = (crop_mask[8] > 0.5).any(dim=0).nonzero().flatten(); rows = (crop_mask[8] > 0.5).any(dim=1).nonzero().flatten()
    assert (int(cols[-1]) - int(cols[0]) + 1) / (int(rows[-1]) - int(rows[0]) + 1) == pytest.approx(80 / 30, rel=0.08)
    assert (int(cols[0]) + int(cols[-1])) / 2 == pytest.approx(128, abs=6)
    # an unchanged crop pasted back gives the shot back; a changed one lands on the sign
    same, _ = nodes_track.BSH3StableStitch().stitch(frames, crop, track, 4, 4, 0, 8)
    assert float((same - frames).abs().mean()) < 0.01
    out, paste = nodes_track.BSH3StableStitch().stitch(frames, 1.0 - crop, track, 4, 4, 0, 8)
    x = 60 + 6 * 8
    assert float((out[8, 75:95, x + 10:x + 70] - (1.0 - frames[8, 75:95, x + 10:x + 70])).abs().max()) < 0.08
    assert torch.equal(out[8, :30], frames[8, :30]) and paste.shape == (16, 180, 320)
    # twice the size, same proportions: accepted; another shape: explained
    big = torch.nn.functional.interpolate(crop.movedim(-1, 1), scale_factor=2, mode="bilinear").movedim(1, -1)
    assert nodes_track.BSH3StableStitch().stitch(frames, big, track, 4, 4, 0, 8)[0].shape == frames.shape
    with pytest.raises(ValueError, match="proportions"):
        nodes_track.BSH3StableStitch().stitch(frames, torch.zeros((16, 256, 256, 3)), track, 0, 0, 0, 0)
    auto = node.crop(frames, mask, 256, 1.5, 3.0, T.SCALE_FIXED, False, 0, 0, 0.0, 0.0, aspect=T.ASPECT_AUTO)
    assert (auto[4], auto[5]) == (256, 96) and "window shape from the mask: 21:9" in auto[7]


def test_stable_crop_wide_is_enlarged_with_lanczos():
    frames, mask = _wide_shot()
    node = nodes_track.BSH3StableCrop()
    out = node.crop(frames, mask, 512, 1.5, 3.0, T.SCALE_FIXED, False, 0, 0, 0.0, 0.0, aspect="16:9")
    assert (out[4], out[5]) == (512, 288) and out[0].shape == (16, 288, 512, 3) and "enlarged with Lanczos" in out[7]   # a 120 px window, x4.27
    own = node.crop(frames, mask, 0, 1.5, 3.0, T.SCALE_FIXED, False, 0, 0, 0.0, 0.0, aspect="16:9")
    assert (own[4], own[5]) == (128, 64) and own[0].shape == (16, 64, 128, 3)                                         # native: 128 x 64

def test_info_warns_when_the_window_outgrows_the_crop():
    n, w, h = 12, 400, 300
    frames, mask = torch.rand((n, h, w, 3)), torch.zeros((n, h, w))
    for i in range(n):                                   # something that comes towards the camera: 20 px to 240 px
        half = 10 + 10 * i
        mask[i, 150 - half:150 + half, 200 - half:200 + half] = 1.0
    info = nodes_track.BSH3StableCrop().crop(frames, mask, 96, 1.2, 0.0, T.SCALE_FOLLOW, False, 0, 0, 0.0, 0.0)[7]
    assert "the window is larger than the crop" in info and "Raise size" in info
    calm = nodes_track.BSH3StableCrop().crop(frames, mask, 288, 1.2, 0.0, T.SCALE_FOLLOW, False, 0, 0, 0.0, 0.0)[7]
    assert "larger than the crop" not in calm


def test_a_window_smaller_than_the_mask_takes_a_part_of_it():
    n, w, h = 8, 400, 300
    frames, mask = torch.rand((n, h, w, 3)), torch.zeros((n, h, w))
    mask[:, 50:250, 150:250] = 1.0                                   # a tall object, 100 x 200 px
    node = nodes_track.BSH3StableCrop()
    crop, crop_mask, track, window, cw, ch, grew, info = node.crop(frames, mask, 128, 0.5, 0.0, T.SCALE_FIXED, False, 0, 0, 0.0, -0.25, aspect="1:1")
    cx, cy, side = track["path"][0]
    assert side == pytest.approx(100.0) and cx == pytest.approx(200.0) and cy == pytest.approx(100.0)      # its upper half: 200 px x 0.5, moved up a quarter
    assert float(crop_mask[:, 8:-8, 8:-8].min()) == pytest.approx(1.0, abs=1e-3)                              # the window lies inside the object
    out, paste = nodes_track.BSH3StableStitch().stitch(frames, 1.0 - crop, track, 0, 0, 0, 8)
    assert float(paste[0, 100, 200]) == pytest.approx(1.0, abs=1e-3) and float(paste[0, 200, 200]) == 0.0    # only that part returns to the shot
    assert torch.equal(out[0, 160:], frames[0, 160:])


def _leaving(n=20, w=320, h=200, size=60, speed=12):
    """A square of noise that crosses the right edge of the frame at a steady speed."""
    g = torch.Generator().manual_seed(9)
    texture = torch.rand((size, size, 3), generator=g)
    frames, mask, true = torch.rand((n, h, w, 3), generator=g) * 0.2, torch.zeros((n, h, w)), []
    for i in range(n):
        x0 = 150 + speed * i
        x1 = min(w, x0 + size)
        if x1 > x0:
            frames[i, 70:70 + size, x0:x1] = texture[:, :x1 - x0]
            mask[i, 70:70 + size, x0:x1] = 1.0
        true.append(x0 + size / 2.0)
    return frames, mask, true


def test_boxes_cut_by_the_edge_are_completed():
    frames, mask, true = _leaving()
    seen = T.mask_boxes(mask)
    boxes, done = T.complete_boxes(seen, 320, 200)
    i = 12                                                     # x0 = 294: only 26 of its 60 px are still in the picture
    assert seen[i][2] - seen[i][0] == pytest.approx(26.0) and done >= 4
    assert boxes[i][0] == pytest.approx(294.0) and boxes[i][2] == pytest.approx(354.0, abs=1.5)     # rebuilt beyond the edge from its proportions
    assert boxes[3] == seen[3]                                 # a box that touches no edge is left alone
    assert 0.5 * (boxes[i][0] + boxes[i][2]) == pytest.approx(true[i], abs=1.0)
    # too little of the subject seen whole: nothing is guessed
    assert T.complete_boxes(seen[10:], 320, 200) == (seen[10:], 0)
    # both dimensions cut (a corner): the size follows the trend of the last whole frames
    grow = [(100.0 - 5 * k, 100.0 - 5 * k, 140.0 + 5 * k, 140.0 + 5 * k) for k in range(8)]
    corner, _ = T.complete_boxes([(b[0], b[1], b[2], b[3]) for b in grow[:8]] + [(150.0, 0.0, 200.0, 60.0)], 200, 200)
    assert corner[8][3] - corner[8][1] == pytest.approx(127.0, rel=0.12) and corner[8][0] == 150.0 and corner[8][3] == 60.0      # 110 px a frame ago, and growing


def test_leave_frame_keeps_a_leaving_subject_still_in_the_crop():
    frames, mask, true = _leaving()
    node = nodes_track.BSH3StableCrop()
    def drift(result):                                         # where the subject's left edge sits inside the crop, frame by frame
        crop_mask, out = result[1], []
        for i in (4, 8, 11, 12, 13):
            cols = (crop_mask[i] > 0.5).any(dim=0).nonzero().flatten()
            out.append(int(cols[0]))
        return max(out) - min(out)
    inside = node.crop(frames, mask, 128, 1.6, 0.0, T.SCALE_FIXED, False, 0, 0, 0.0, 0.0)
    free = node.crop(frames, mask, 128, 1.6, 0.0, T.SCALE_FIXED, False, 0, 0, 0.0, 0.0, leave_frame=True)
    assert drift(inside) > 20 and drift(free) <= 3             # held by the frame it slides; free to leave, it stays put
    assert "leave_frame" in free[7] and free[2]["path"][13][0] > 320 - 48      # the window itself has gone past the edge
    assert float(free[1][13][:, 100:].max()) == 0.0            # outside the picture the mask is empty
    # the way back: only what lies inside the frame is pasted, and an unchanged crop returns the shot
    same, paste = nodes_track.BSH3StableStitch().stitch(frames, free[0], free[2], 2, 2, 0, 4)
    assert same.shape == frames.shape and float((same - frames).abs().mean()) < 0.01
    out, _ = nodes_track.BSH3StableStitch().stitch(frames, 1.0 - free[0], free[2], 2, 2, 0, 4)
    assert float(out[13, 80:120, 310:318].mean()) == pytest.approx(float((1.0 - frames[13, 80:120, 310:318]).mean()), abs=0.05)


# ----------------------------------------------------------------------------- the anchor frame
def test_window_pixels_and_anchor_scores():
    path = [(50, 50, 40), (50, 50, 80), (10, 50, 80)]
    assert T.window_pixels(path, 200, 100) == [1600.0, 6400.0, 4000.0]          # the third window hangs 30 px out of the picture
    assert T.window_pixels([(50, 50, 40)], 200, 100, (1.0, 0.5)) == [800.0]
    assert T.anchor_scores(path, 200, 100, coverage=[1.0, 0.25, 1.0]) == [1600.0, 1600.0, 4000.0]
    assert T.anchor_scores(path, 200, 100, coverage=[0.5]) == [800.0, 3200.0, 2000.0]


def test_pick_anchor():
    assert T.pick_anchor([1, 5, 2]) == 1
    assert T.pick_anchor([1, 5, 4.9]) == 2 and T.pick_anchor([4.9, 5, 2]) == 0     # an end frame within 3 % of the best is preferred
    assert T.pick_anchor([3, 3, 3]) == 2
    assert T.pick_anchor([1, 5, 2], T.ANCHOR_FIRST) == 0 and T.pick_anchor([1, 5, 2], T.ANCHOR_LAST) == 2
    assert T.pick_anchor([1, 5, 2], T.ANCHOR_INDEX, 1) == 1 and T.pick_anchor([1, 5, 2], T.ANCHOR_INDEX, -1) == 2
    with pytest.raises(ValueError, match="outside the clip's 3 frames"):
        T.pick_anchor([1, 5, 2], T.ANCHOR_INDEX, 3)
    with pytest.raises(ValueError, match="no frames"):
        T.pick_anchor([])
    assert "last_frame" in T.describe_anchor(2, [1, 5, 2]) and "first_frame" in T.describe_anchor(0, [1, 5, 2])
    middle = T.describe_anchor(1, [1, 5, 2])
    assert "frame 2 of 3" in middle and "frame_idx 1" in middle and "Add Guide" in middle and "5.0x" in middle


def _approach(n=12, h=120, w=200):
    """A textured square that grows as it comes closer: 16 px wide in the first frame, 4 px more in each one."""
    frames, boxes = torch.full((n, h, w, 3), 0.2), []
    for i in range(n):
        s = 16 + 4 * i
        x, y = 100 - s // 2, 60 - s // 2
        frames[i, y:y + s, x:x + s] = _texture(1, s, s, seed=i)[0]
        boxes.append((x, y, x + s, y + s))
    return frames, _box_mask(n, h, w, boxes)


def test_anchor_frame_picks_where_the_subject_is_largest():
    crop_node, anchor = nodes_track.BSH3StableCrop(), nodes_track.BSH3AnchorFrame()
    frames, mask = _approach()
    crop, crop_mask, track, *_ = crop_node.crop(frames, mask, 96, 1.5, 0.0, T.SCALE_FOLLOW, False, 0, 0, 0.0, 0.0)
    frame, idx, info = anchor.pick_frame(crop, track, T.ANCHOR_LARGEST, 0)
    assert idx == 11 and frame.shape == (1, 96, 96, 3) and torch.equal(frame[0], crop[11]) and "last_frame" in info
    # it comes closer and leaves again: the best frame is inside the clip
    there, back = torch.cat([frames, frames.flip(0)[1:]]), torch.cat([mask, mask.flip(0)[1:]])
    crop, crop_mask, track, *_ = crop_node.crop(there, back, 96, 1.5, 0.0, T.SCALE_FOLLOW, False, 0, 0, 0.0, 0.0)
    frame, idx, info = anchor.pick_frame(crop, track, T.ANCHOR_LARGEST, 0)
    assert idx == 11 and "Add Guide" in info and "frame_idx 11" in info and torch.equal(frame[0], crop[11])
    # a window of one fixed size holds the same pixels in every frame: only the mask tells where the subject is largest
    crop, crop_mask, track, *_ = crop_node.crop(there, back, 96, 1.5, 0.0, T.SCALE_FIXED, False, 0, 0, 0.0, 0.0)
    assert anchor.pick_frame(crop, track, T.ANCHOR_LARGEST, 0)[1] == 22
    assert anchor.pick_frame(crop, track, T.ANCHOR_LARGEST, 0, crop_mask)[1] == 11
    # walking away: the first frame is the one
    crop, crop_mask, track, *_ = crop_node.crop(frames.flip(0), mask.flip(0), 96, 1.5, 0.0, T.SCALE_FOLLOW, False, 0, 0, 0.0, 0.0)
    frame, idx, info = anchor.pick_frame(crop, track, T.ANCHOR_LARGEST, 0, crop_mask)
    assert idx == 0 and "first_frame" in info
    assert anchor.pick_frame(crop, track, T.ANCHOR_INDEX, -2)[1] == 10 and anchor.pick_frame(crop, track, T.ANCHOR_LAST, 0)[1] == 11
    with pytest.raises(ValueError, match="same H3 Stable Crop"):
        anchor.pick_frame(crop[:5], track, T.ANCHOR_LARGEST, 0)


def test_anchor_insert_puts_the_still_in_its_frame():
    insert = nodes_track.BSH3AnchorInsert()
    crop = _texture(6, 64, 96) * torch.linspace(0.5, 1.0, 6).reshape(6, 1, 1, 1)
    still = torch.full((1, 256, 384, 3), 0.9)                                    # four times the crop, same proportions
    out, first, last, fitted, info = insert.insert(crop, -1, still)
    assert out.shape == crop.shape and fitted.shape == (1, 64, 96, 3) and first is None and last is fitted
    assert torch.equal(out[:5], crop[:5]) and float((out[5] - 0.9).abs().max()) < 1e-3 and float((fitted - 0.9).abs().max()) < 1e-3
    assert "frame 6 of 6" in info and "last_frame" in info and "384x256" in info
    out, first, last, fitted, info = insert.insert(crop, 2, still)               # inside the clip: neither end carries it
    assert torch.equal(out[:2], crop[:2]) and torch.equal(out[3:], crop[3:]) and float((out[2] - 0.9).abs().max()) < 1e-3
    assert first is None and last is None and fitted is not None and "Add Guide" in info and "frame_idx 2" in info
    out, first, last, fitted, info = insert.insert(crop, 0, torch.full((1, 128, 192, 4), 0.5))      # a still with an alpha channel
    assert first is fitted and last is None and fitted.shape == (1, 64, 96, 3) and float((out[0] - 0.5).abs().max()) < 1e-3 and "first_frame" in info
    assert torch.equal(insert.insert(crop, 0, crop[3:4])[0][0], crop[3])        # already at the crop's size: the pixels themselves
    # no still yet: the workflow runs as a plain refine
    out, first, last, fitted, info = insert.insert(crop, -1)
    assert out is crop and first is None and last is None and fitted is None and "no still" in info
    with pytest.raises(ValueError, match="different proportions"):
        insert.insert(crop, 0, torch.zeros((1, 256, 256, 3)))
    with pytest.raises(ValueError, match="outside the crop's 6 frames"):
        insert.insert(crop, 6, still)


def test_reverse_clip_and_back():
    reverse = nodes_track.BSH3ReverseClip()
    images = (torch.arange(5).float() / 10).reshape(5, 1, 1, 1).expand(5, 4, 6, 3).clone()
    mask = (torch.arange(5).float() / 10).reshape(5, 1, 1).expand(5, 4, 6).clone()
    audio = {"waveform": torch.arange(8).float().reshape(1, 1, 8), "sample_rate": 44100}
    r, m, a = reverse.reverse(images, mask, audio)
    assert float(r[0, 0, 0, 0]) == pytest.approx(0.4) and float(m[4, 0, 0]) == 0.0
    assert a["waveform"][0, 0].tolist() == [7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0] and a["sample_rate"] == 44100
    assert audio["waveform"][0, 0, 0] == 0.0                                    # the sound that came in is left as it was
    r2, m2, a2 = reverse.reverse(r, m, a)
    assert torch.equal(r2, images) and torch.equal(m2, mask) and torch.equal(a2["waveform"], audio["waveform"])
    r, m, a = reverse.reverse(images)
    assert m.shape == (5, 4, 6) and float(m.sum()) == 0.0 and a is None
    assert reverse.reverse(images, torch.ones((1, 4, 6)))[1].shape == (1, 4, 6)


# ----------------------------------------------------------------------------- the limit of enlargement
def test_limit_enlarge_holds_the_window_and_fades_what_is_too_small():
    path = [(400, 300, s) for s in (50, 100, 160, 200, 400)]
    out, weights = T.limit_enlarge(path, 800, 4.0, 800, 600)
    assert [p[2] for p in out] == [200, 200, 200, 200, 400]                      # never below 800 / 4
    assert weights == pytest.approx([0.0, 0.0, 0.75, 1.0, 1.0])                  # x16 and x8 are left alone, x5 fades, x4 and x2 are pasted
    assert T.limit_enlarge(path, 800, 0.0, 800, 600) == (path, None)             # 0 = no limit
    assert T.limit_enlarge(path, 800, 4.0, 800, 600, fade=False)[1] is None
    assert T.limit_enlarge(path, 800, 16.0, 800, 600) == (path, None)            # a limit that is never reached changes nothing
    # a window that grows next to the edge stays inside the picture; one that may leave the frame keeps its centre
    edge, _ = T.limit_enlarge([(30, 20, 50)], 800, 4.0, 800, 600)
    assert edge == [(100.0, 100.0, 200.0)]
    free, _ = T.limit_enlarge([(30, 20, 50)], 800, 4.0, 800, 600, inside=False)
    assert free == [(30, 20, 200.0)]
    wide, _ = T.limit_enlarge([(400, 300, 50)], 800, 4.0, 800, 600, aspect=(1.0, 0.5))
    assert wide == [(400, 300, 200.0)]
    small, _ = T.limit_enlarge([(60, 50, 50)], 800, 4.0, 120, 100)                # the picture itself is smaller than the floor
    assert small == [(60.0, 50.0, 100.0)]
    note = T.describe_limit(path, out, weights, 800, 4.0)
    assert "held at 200 px on 3 frame(s) (0 to 2)" in note and "x16.0" in note and "fades the paste out on 1 frame(s) and leaves 2" in note
    assert "never reached" in T.describe_limit(path, path, None, 800, 16.0)


def test_stable_crop_with_a_limit_of_enlargement():
    crop_node, stitch = nodes_track.BSH3StableCrop(), nodes_track.BSH3StableStitch()
    frames, mask = _approach()                                                   # the subject is 16 px wide at first, 60 px at the end
    args = (frames, mask, 96, 1.5, 0.0, T.SCALE_FOLLOW, False, 0, 0, 0.0, 0.0)
    free = crop_node.crop(*args)
    assert free[2]["weight"] is None and min(p[2] for p in free[2]["path"]) == pytest.approx(24.0) and "max_enlarge" not in free[7]
    crop, crop_mask, track, *rest = crop_node.crop(*args, max_enlarge=2.0)
    sides = [p[2] for p in track["path"]]
    assert min(sides) == pytest.approx(48.0) and sides[0] == pytest.approx(48.0) and sides[-1] == pytest.approx(90.0)
    assert track["weight"][0] == 0.0 and track["weight"][2] == pytest.approx(2.0 - 32.0 / 24.0) and track["weight"][4:] == [1.0] * 8
    info = rest[-1]
    assert "max_enlarge x2" in info and "held at 48 px" in info and "leaves 1 as the shot has them (0 to 0)" in info
    # in the crop the subject is no longer blown up: it fills a third of the window instead of two thirds
    assert float(crop_mask[0].mean()) < 0.5 * float(free[1][0].mean())
    refined = (crop * 0.5 + 0.5).clamp(0, 1)
    out, paste = stitch.stitch(frames, refined, track, 0, 0, 0, 0)
    assert torch.equal(out[0], frames[0]) and float(paste[0].max()) == 0.0        # too small to redraw: the shot's own frame
    assert 0.0 < float(paste[2].max()) < 1.0 and float(paste[6].max()) == pytest.approx(1.0)
    assert not torch.equal(out[6], frames[6])
    # a window of one fixed size takes the limit but nothing fades
    fixed = crop_node.crop(frames, mask, 96, 1.0, 0.0, T.SCALE_FIXED, False, 0, 0, 0.0, 0.0, max_enlarge=1.2)
    assert fixed[2]["weight"] is None and fixed[2]["path"][0][2] == pytest.approx(80.0)
    # size 0 is the window's own pixels: nothing to limit
    native = crop_node.crop(frames, mask, 0, 1.5, 0.0, T.SCALE_FOLLOW, False, 0, 0, 0.0, 0.0, max_enlarge=2.0)
    assert native[2]["weight"] is None and "max_enlarge" not in native[7]
