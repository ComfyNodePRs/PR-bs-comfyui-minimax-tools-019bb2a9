# SPDX-License-Identifier: GPL-3.0-only
"""Media helpers on small CPU tensors."""
import pytest

from bs_minimax_tools import h3_media as M

torch = pytest.importorskip("torch")


def _clip(n=30, h=48, w=80):
    return torch.rand((n, h, w, 3), generator=torch.Generator().manual_seed(1))


# ----------------------------------------------------------------------------- pure helpers
def test_resample_indices():
    assert M.resample_indices(10, 24) == list(range(10))
    idx = M.resample_indices(30, 30)          # one second of 30 fps -> 24 frames
    assert len(idx) == 24 and idx[0] == 0 and idx[-1] <= 29 and idx == sorted(idx)
    up = M.resample_indices(12, 12)           # one second of 12 fps -> 24 frames, each used twice
    assert len(up) == 24 and max(up) == 11
    assert M.resample_indices(0, 24) == []


def test_fit_length():
    assert M.fit_length(120, "nearest") == 124
    assert M.fit_length(120, "trim down") == 107
    assert M.fit_length(120, "pad up (hold last frame)") == 124
    assert M.fit_length(120, "nearest", target_frames=200) == 209
    assert M.fit_length(3, "trim down") == 5


def test_spans_from_energy():
    energy = [0.0] * 100
    for i in list(range(30, 45)) + list(range(48, 53)) + [70] + list(range(90, 100)):
        energy[i] = 0.2
    spans = M.spans_from_energy(energy, 0.1, min_len=4, pad=2, merge_gap=4)
    assert spans == [(28, 54), (88, 99)]                 # two bursts merged, the single frame ignored, clamped at the end
    assert M.format_spans(spans) == "28-54, 88-99"
    assert M.format_spans(spans, base=1) == "29-55, 89-100"
    assert M.parse_spans("28-54, 88-99") == spans
    assert M.spans_from_energy([0.0] * 10, 0.1) == []
    assert M.relative_threshold([0.0] + [0.01] * 50 + [0.3] * 5, 2.5, floor=0.02) == 0.025


def test_pchip_matches_scipy():
    scipy_interp = pytest.importorskip("scipy.interpolate")
    xs, ys = zip(*M.DEVELOP_V3)
    ref = scipy_interp.PchipInterpolator(xs, ys)
    for i in range(0, 1001):
        x = i / 10.0
        assert M.pchip_eval(xs, ys, x) == pytest.approx(float(ref(x)), abs=1e-9)


def test_tone_lut_is_monotone_and_hits_the_points():
    lut = M.tone_lut(M.DEVELOP_V3, 1001)
    assert all(b >= a for a, b in zip(lut, lut[1:]))
    for x, y in M.DEVELOP_V3:
        assert lut[int(round(x * 10))] == pytest.approx(y, abs=1e-9)
    assert M.parse_curve("0:7, 100:100, 50:57") == ((0.0, 7.0), (50.0, 57.0), (100.0, 100.0))
    with pytest.raises(ValueError):
        M.parse_curve("0, 50, 100")


# ----------------------------------------------------------------------------- tensors
def test_conform_video_length_and_canvas():
    out, info = M.conform_video(_clip(30, 48, 80), 24.0, "nearest", 0, 0, 0, "crop (fill)", 384)
    assert info["frames"] == 22 and out.shape[0] == 22 and info["trimmed"] == 8
    assert out.shape[1] % 32 == 0 and out.shape[2] % 32 == 0 and (info["width"], info["height"]) == (out.shape[2], out.shape[1])
    assert out.min() >= 0 and out.max() <= 1
    padded, info = M.conform_video(_clip(30), 24.0, "pad up (hold last frame)", 0, 0, 0, "crop (fill)", 384, resize=False)
    assert padded.shape == (39, 48, 80, 3) and info["held"] == 9
    assert torch.equal(padded[-1], padded[29]) and torch.equal(padded[38], padded[30])


def test_conform_video_retime_and_fit():
    out, info = M.conform_video(_clip(60), 30.0, "nearest", 0, 64, 64, "pad (letterbox)")
    assert info["retimed"] and info["frames"] == 56 and out.shape == (56, 64, 64, 3)   # 60 f @30 -> 48 @24 -> 56
    assert float(out[:, 0].abs().max()) == 0.0                                          # letterbox bars are black
    forced, info = M.conform_video(_clip(10), 24.0, "nearest", 22, 64, 32, "stretch")
    assert forced.shape == (22, 32, 64, 3)
    with pytest.raises(ValueError):
        M.conform_video(torch.zeros((4, 4, 3)))


def test_pick_frames():
    clip = _clip(124, 16, 16)
    frames, src = M.pick_frames(clip, [0, 34, 68, 102, 123])
    assert src == [0, 34, 68, 102, 123] and torch.equal(frames[1], clip[34])
    half = _clip(62, 16, 16)                    # a draft with half the frames
    _, src = M.pick_frames(half, [0, 68, 123], target_frames=124)
    assert src == [0, 34, 61]
    assert M.pick_frames(clip, [-1])[1] == [123]


def test_conform_audio_sizes_the_clip():
    audio = {"waveform": torch.ones((1, 2, 48000 * 4)), "sample_rate": 48000}       # 4 s
    out, info = M.conform_audio(audio, 0, lead_silence=0.5, tail_silence=0.5)
    assert info["frames"] == 124                                                     # 5 s -> 120 f -> 124
    assert out["waveform"].shape == (1, 2, round(124 / 24 * 48000))
    assert float(out["waveform"][..., :24000].abs().max()) == 0.0                    # the lead is silent
    assert float(out["waveform"][0, 0, 24000]) == 1.0
    assert "5.17" in M.describe_audio(info)


def test_conform_audio_to_a_given_clip():
    audio = {"waveform": torch.ones((1, 1, 32000 * 6)), "sample_rate": 32000}
    out, info = M.conform_audio(audio, 107, fade_out_ms=50)                          # 4.46 s clip, audio is cut
    assert out["waveform"].shape[-1] == round(107 / 24 * 32000) and info["trimmed_seconds"] > 1.5
    assert float(out["waveform"][0, 0, -1]) == 0.0 and float(out["waveform"][0, 0, 0]) == 1.0
    assert "cut from the end" in M.describe_audio(info)
    short = {"waveform": torch.ones((2, 8000)), "sample_rate": 8000}                 # [C, T] is accepted
    out, info = M.conform_audio(short, 124)
    assert out["waveform"].shape == (1, 2, round(124 / 24 * 8000)) and info["padded_seconds"] > 4


def test_motion_energy_finds_the_fast_part():
    n, h, w = 60, 64, 96
    clip = torch.zeros((n, h, w, 3))
    for i in range(n):
        x = i if i < 20 or i >= 40 else 20 + (i - 20) * 4        # slow, then fast, then slow
        x = min(w - 12, x)
        clip[i, 20:44, x:x + 12] = 1.0
    energy = M.motion_energy(clip)
    assert len(energy) == n and energy[0] == 0.0
    fast = sum(energy[22:38]) / 16
    slow = sum(energy[2:18]) / 16
    assert fast > slow * 2
    spans = M.spans_from_energy(energy, (fast + slow) / 2, min_len=4, pad=0, merge_gap=2)
    assert len(spans) == 1 and 19 <= spans[0][0] <= 23 and 36 <= spans[0][1] <= 41
    plot = M.energy_plot(energy, (fast + slow) / 2, spans, 256, 64)
    assert plot.shape == (1, 64, 256, 3) and 0 <= float(plot.min()) and float(plot.max()) <= 1
    assert M.motion_energy(clip[:1]) == [0.0]


def test_lab_roundtrip():
    rgb = torch.rand((2, 8, 8, 3), generator=torch.Generator().manual_seed(3))
    assert torch.allclose(M.lab_to_rgb(M.rgb_to_lab(rgb)), rgb, atol=2e-4)
    white = M.rgb_to_lab(torch.ones((1, 3)))
    assert float(white[0, 0]) == pytest.approx(100.0, abs=1e-2) and float(white[0, 1:].abs().max()) < 1e-2
    grey = M.rgb_to_lab(torch.full((1, 3), 0.5))
    assert float(grey[0, 0]) == pytest.approx(53.39, abs=0.05)


def test_develop_follows_the_curve():
    grey = torch.linspace(0, 1, 32).view(1, 1, 32, 1).repeat(1, 4, 1, 3)
    out = M.develop(grey)
    lin, lout = M.rgb_to_lab(grey)[..., 0], M.rgb_to_lab(out)[..., 0]
    xs, ys = zip(*M.DEVELOP_V3)
    for i in (0, 5, 12, 20, 31):
        assert float(lout[0, 0, i]) == pytest.approx(M.pchip_eval(xs, ys, float(lin[0, 0, i])), abs=0.15)
    assert float(lout[0, 0, 0]) == pytest.approx(7.0, abs=0.15)           # black is lifted to L* 7
    assert float(M.rgb_to_lab(out)[..., 1:].abs().max()) < 0.3            # neutrals stay neutral
    assert torch.equal(M.develop(grey, strength=0.0), grey)
    half = M.rgb_to_lab(M.develop(grey, strength=0.5))[..., 0]
    assert float(half[0, 0, 0]) == pytest.approx(3.5, abs=0.15)


def test_develop_keeps_colour_and_alpha():
    img = torch.rand((1, 6, 6, 4), generator=torch.Generator().manual_seed(5)) * 0.5 + 0.2
    out = M.develop(img)
    assert out.shape == img.shape and torch.equal(out[..., 3], img[..., 3])
    before, after = M.rgb_to_lab(img[..., :3]), M.rgb_to_lab(out[..., :3])
    inside = (out[..., :3] > 0.002).all(-1) & (out[..., :3] < 0.998).all(-1)       # not clipped by the gamut
    assert float((after[..., 1:] - before[..., 1:]).abs()[inside].max()) < 0.5


# ----------------------------------------------------------------------------- grade and LUT
def test_grade_controls_do_what_they_say():
    img = torch.rand((2, 8, 8, 3), generator=torch.Generator().manual_seed(3)) * 0.6 + 0.2
    lab0 = M.rgb_to_lab(img)
    assert M.develop(img, None, 0.0) is img                                   # everything neutral: untouched
    brighter = M.rgb_to_lab(M.develop(img, None, 0.0, exposure=1.0))
    assert float((brighter[..., 0] - lab0[..., 0]).mean()) > 10
    grey = M.rgb_to_lab(M.develop(img, None, 0.0, saturation=0.0))
    assert float(grey[..., 1:].abs().max()) < 0.5 and float((grey[..., 0] - lab0[..., 0]).abs().max()) < 0.5
    lifted = M.rgb_to_lab(M.develop(img, None, 0.0, shadows=1.0))
    assert float((lifted[..., 0] - lab0[..., 0]).min()) >= -0.01 and float((lifted[..., 0] - lab0[..., 0]).mean()) > 3
    warm = M.develop(img, None, 0.0, temperature=1.0)
    assert float(warm[..., 0].mean()) > float(img[..., 0].mean()) and float(warm[..., 2].mean()) < float(img[..., 2].mean())
    green = M.develop(img, None, 0.0, tint=-1.0)
    assert float(green[..., 1].mean()) > float(img[..., 1].mean())


def test_contrast_and_zones_keep_black_and_white():
    l = torch.linspace(0, 100, 101)
    for c in (-1.0, -0.4, 0.4, 1.0):
        out = M.contrast_l(l, c)
        assert float(out[0]) == pytest.approx(0.0, abs=1e-4) and float(out[-1]) == pytest.approx(100.0, abs=1e-4)
        assert float(out[50]) == pytest.approx(50.0, abs=1e-4)
        assert bool((out[1:] >= out[:-1]).all())                               # monotone: no tone reversals
        assert (float(out[75]) > 75.0) == (c > 0)
    up = M.zones_l(l, 1.0, 0.0)
    assert float(up[0]) == 0.0 and float(up[-1]) == pytest.approx(100.0, abs=1e-4) and float(up[25]) > 40
    assert bool((up[1:] >= up[:-1]).all())
    grey = torch.full((1, 2, 2, 3), 0.5)
    assert float(M.rgb_to_lab(M.develop(grey, None, 0.0, temperature=1.0))[..., 0].mean()) == pytest.approx(53.39, abs=0.1)


def test_cube_parser_and_application():
    lut = M.parse_cube(M.identity_cube(9))
    assert (lut.size, lut.dims, len(lut.rows)) == (9, 3, 729) and lut.title == "identity"
    img = torch.rand((3, 5, 7, 4), generator=torch.Generator().manual_seed(9))
    same = M.apply_lut(img, lut)
    assert torch.allclose(same, img, atol=1e-5) and torch.equal(same[..., 3], img[..., 3])
    swap = M.CubeLUT(9, 3, [(b, g, r) for r, g, b in lut.rows])              # red and blue exchanged: checks the axis order
    assert torch.allclose(M.apply_lut(img, swap)[..., :3], img[..., :3].flip(-1), atol=1e-5)
    assert M.apply_lut(img, swap, 0.0) is img
    one = M.parse_cube("# comment\nLUT_1D_SIZE 3\n0 0 0\n0.25 0.5 0.75\n1 1 1\n")
    assert M.apply_lut(torch.full((1, 2, 2, 3), 0.5), one)[0, 0, 0].tolist() == pytest.approx([0.25, 0.5, 0.75])
    wide = M.parse_cube("LUT_1D_SIZE 2\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 2 2 2\n0 0 0\n1 1 1\n")
    assert M.apply_lut(torch.full((1, 1, 1, 3), 0.5), wide)[0, 0, 0].tolist() == pytest.approx([0.25, 0.25, 0.25])


@pytest.mark.parametrize("text, message", [
    ("0 0 0\n1 1 1\n", "not a .cube LUT"),
    ("LUT_3D_SIZE 2\n0 0 0\n", "says 8 rows but has 1"),
    ("LUT_1D_SIZE 2\nDOMAIN_MAX 0 0 0\n0 0 0\n1 1 1\n", "domain is empty"),
])
def test_cube_parser_errors(text, message):
    with pytest.raises(ValueError) as err:
        M.parse_cube(text)
    assert message in str(err.value)


def test_sample_lut_shipped_with_the_pack_is_a_valid_look():
    import os
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "luts", "bs_warm_print.cube")
    lut = M.load_cube(path)
    assert lut.size == 17 and lut.dims == 3
    black, white = lut.rows[0], lut.rows[-1]
    assert max(black) < 0.06                               # black stays black
    assert min(white) > 0.9                                # white stays bright
    assert white[0] > white[2]                             # highlights lean warm


def test_peak_gate_follows_the_clip():
    assert abs(M.peak_gate([0.0, 0.1, 0.26]) - 0.143) < 1e-6          # a share of the clip's own peak
    assert M.peak_gate([0.0, 0.05, 0.07]) == 0.08                      # a calm clip stays under the floor
    assert M.peak_gate([]) == 0.08 and M.peak_gate([0.0, 0.4], floor=0.3) == 0.3


def test_slowed_clock_budget_and_passes():
    # one drawing per frame, held 4 frames, plus the context the clip has on each side
    assert M.slowed_frames([(72, 96)], 124) == 25 * 4 + 24
    assert M.slowed_frames([(104, 123)], 124) == 20 * 4 + 12           # no frames after the clip's end
    assert M.slowed_frames([(0, 123)], 124) == 496                     # a whole 5 s clip leaves the trained range
    assert M.slowed_frames([(0, 123)], 124, every=2) == 248
    assert M.split_passes([(72, 96)], 124) == [[(72, 96)]]
    two = M.split_passes([(0, 123)], 124)
    assert two == [[(0, 61)], [(62, 123)]] and all(M.slowed_frames(p, 124) <= 362 for p in two)
    many = M.split_passes([(10, 60), (100, 180), (200, 215)], 240)
    assert [a for p in many for a in p] == [(10, 60), (100, 180), (200, 215)]
    assert all(M.slowed_frames(p, 240) <= 362 for p in many)
    assert M.split_passes([], 124) == []


def test_clip_passes_and_cover():
    assert M.clip_passes(124) == [[(0, 61)], [(62, 123)]]               # a 5 s clip: two slowed passes
    assert M.clip_passes(61) == [[(0, 60)]]                             # short enough for one
    assert M.clip_passes(61, parts=2) == [[(0, 29)], [(30, 60)]]        # ...or as many equal parts as asked
    three = M.clip_passes(245)
    assert [p[0][0] for p in three] == [0, 82, 163] and three[-1][0][1] == 244
    assert all(M.slowed_frames(p, 245) <= 362 for p in three)
    assert M.clip_passes(3, parts=8) == [[(0, 0)], [(1, 1)], [(2, 2)]]  # never more passes than frames
    assert M.spans_cover([(1, 2), (5, 9)], 7) == [False, True, True, False, False, True, True]


def test_pictures_are_resized_with_lanczos():
    """Whatever the pack enlarges before the model sees it goes through its own Lanczos, never an upscale model."""
    from bs_minimax_tools import lanczos

    img = torch.rand((2, 24, 32, 3), generator=torch.Generator().manual_seed(3))
    big = M._resize_frames(img, 64, 48, "stretch")
    assert big.shape == (2, 48, 64, 3) and float(big.min()) >= 0.0 and float(big.max()) <= 1.0
    assert torch.equal(big, lanczos.resize(img.movedim(-1, 1), 64, 48).clamp(0.0, 1.0).movedim(1, -1))
    assert torch.equal(M._resize_frames(img, 32, 24, "stretch"), img)                 # its own size: untouched
    small = M._resize_frames(img, 16, 12, "stretch")                                   # halved: the mean is kept, the kernel widened
    assert float((small.mean() - img.mean()).abs()) < 0.01
