# SPDX-License-Identifier: GPL-3.0-only
"""Frame grid, canvas, guide positions and until/sigma, checked against ComfyUI core's own arithmetic."""
import math

import pytest

from bs_minimax_tools import h3_grid as g


# --- verbatim reference of comfy_extras/nodes_minimax_h3.py (ComfyUI 0.48) ---------------------------
def core_align_frame_count(n):
    while n % 17 != 5:
        n += 1
    return n


def core_video_latent_t(frame_count):
    return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2


def core_temporal_shape(length):
    frame_count = core_align_frame_count(max(5, length))
    duration = frame_count / 24
    return frame_count, core_video_latent_t(frame_count), round(duration * 40)


def core_adapt_canvas(width, height):
    ratio = width / height
    if ratio >= 1.0:
        nom_w, nom_h = 768 * ratio, 768
    else:
        nom_w, nom_h = 768, 768 / ratio
    if nom_w * nom_h > 768 * 1344:
        s = math.sqrt(768 * 1344 / (nom_w * nom_h))
        nom_w, nom_h = nom_w * s, nom_h * s
    return (max(32, round(nom_w / 32) * 32), max(32, round(nom_h / 32) * 32))


def test_frame_grid_matches_core():
    for n in range(1, 800):
        frames, latent_t, ticks = core_temporal_shape(n)
        assert g.align_frame_count(n) == frames
        assert g.video_latent_t(frames) == latent_t
        assert g.audio_ticks(frames) == ticks
        assert g.is_valid_frame_count(frames)


def test_align_down_is_what_core_does_to_reference_videos():
    for n in range(5, 400):
        expected = n
        while expected % 17 != 5:
            expected -= 1
        assert g.align_frame_count_down(n) == expected
    assert g.align_frame_count_down(4) == 0


def test_canvas_matches_core():
    sizes = [(16, 9), (9, 16), (1, 1), (4, 3), (3, 4), (21, 9), (2.39, 1), (1920, 1080), (1080, 1920), (832, 480), (3, 2), (5, 4), (1, 3)]
    for w, h in sizes:
        assert g.adapt_canvas(w, h) == core_adapt_canvas(w, h), (w, h)
    assert g.adapt_canvas(16, 9) == (1344, 768)
    assert g.adapt_canvas(9, 16) == (768, 1344)
    assert g.adapt_canvas(1, 1) == (768, 768)


def test_canvas_is_always_legal():
    for aspect in g.ASPECTS:
        for short in g.TIERS.values():
            w, h = g.canvas_for(aspect, short)
            assert w % 32 == 0 and h % 32 == 0
            if short <= 768:
                assert w * h <= 768 * 1344 * (short / 768) ** 2 * 1.08
            else:
                assert min(w, h) in (short, short + 8, short + 16)
    assert g.canvas_for("2.39:1") == core_adapt_canvas(2.39, 1)
    with pytest.raises(ValueError):
        g.canvas_for("wide")


def test_seconds_and_duration_text():
    assert g.frames_for_seconds(5) == 124
    assert g.duration_text(124) == "5.17"
    assert g.frames_for_seconds(8) == 192 and g.duration_text(192) == "8.00"
    assert g.frames_for_seconds(10) == 243 and g.duration_text(243) == "10.12"
    assert g.frames_for_seconds(15) == 362
    assert g.frames_for_seconds(5, "down") == 107 and g.frames_for_seconds(5, "up") == 124
    assert g.frames_for_seconds(0.1) == 5


def test_plan():
    p = g.plan(5, "16:9")
    assert (p["width"], p["height"], p["frames"], p["duration_text"]) == (1344, 768, 124, "5.17")
    assert p["video_latent_t"] == 37 and p["audio_ticks"] == 207 and not p["notes"]
    draft = g.plan(5, "16:9", 480)
    assert draft["width"] % 32 == 0 and draft["height"] == 480 and draft["width"] > 480
    assert g.plan(2, "16:9")["notes"] and g.plan(20, "16:9")["notes"]
    assert "5.17" in g.describe_plan(p)


def test_legal_lengths():
    lengths = g.legal_lengths()
    assert lengths[0] == 124 and lengths[-1] == 362
    assert all(g.is_valid_frame_count(n) for n in lengths)


def test_guide_snapping():
    assert g.snap_guide_position(0, 124) == 0
    assert g.snap_guide_position(36, 124) == 34
    assert g.snap_guide_position(60, 124) == 68
    assert g.snap_guide_position(-1, 124) == 123          # the last frame is never moved
    assert g.snap_guide_position(123, 124) == 123
    assert g.snap_guide_position(120, 124) == 119          # 7*17, still inside the clip
    assert g.snap_guide_position(9999, 124) == 123


def test_guide_positions_text():
    pos, report = g.guide_positions("0, 1.5, 3s, 72f, end", 124)
    assert pos == [0, 34, 68, 123]
    assert any("dropped" in line for line in report)
    assert g.guide_positions("0, 0.2", 124)[0] == [0]       # too close after snapping
    assert g.guide_positions("12f, 40f", 124, snap=False)[0] == [12, 40]
    with pytest.raises(ValueError):
        g.guide_positions("soon", 124)


def test_keyframe_slots():
    assert g.keyframe_slots(124, 2) == [0, 34, 68, 102, 123]
    assert g.keyframe_slots(124, 2, include_last=False) == [0, 34, 68, 102]
    slots = g.keyframe_slots(243, 1)
    assert slots[0] == 0 and slots[-1] == 242
    assert all(b - a >= 17 for a, b in zip(slots, slots[1:-1]))


def test_until_sigma():
    assert g.until_to_sigma(0.5) == pytest.approx(0.923, abs=1e-3)
    assert g.until_to_sigma(0.9) == pytest.approx(0.571, abs=1e-3)
    assert g.until_to_sigma(1.0) == 0.0 and g.until_to_sigma(0.0) == 1.0
    for u in (0.1, 0.33, 0.5, 0.85, 0.97):
        for shift in (1.0, 3.0, 12.0):
            assert g.sigma_to_until(g.until_to_sigma(u, shift), shift) == pytest.approx(u, abs=1e-9)


def test_steps_guided():
    pika = [1.0, 0.972973, 0.923077, 0.8, 0.571429, 0.333333, 0.0]
    assert g.steps_guided(0.5, pika)[:2] == (2, 6)
    assert g.steps_guided(1.0, pika)[:2] == (6, 6)
    assert g.steps_guided(0.0, pika)[:2] == (0, 6)
    simple = [g.until_to_sigma(i / 20) for i in range(20)] + [0.0]
    assert g.steps_guided(0.85, simple)[:2] == (17, 20)


def test_high_resolution_tiers():
    sizes = {name: g.canvas_for("16:9", short) for name, short in g.TIERS.items()}
    assert sizes == {"final (768)": (1344, 768), "draft (480)": (832, 480), "preview (384)": (672, 384),
                     "HD (1080)": (1920, 1088), "2K (1152)": (2048, 1152), "QHD (1440)": (2560, 1440), "4K (2160)": (3840, 2176)}
    assert g.canvas_for("9:16", 2160) == (2176, 3840) and g.canvas_for("1:1", 1152) == (1152, 1152)
    p = g.plan(5, "16:9", 1152)
    assert (p["width"], p["height"]) == (2048, 1152) and any("native 768" in n for n in p["notes"])
    assert not g.plan(5, "16:9", 768)["notes"]
