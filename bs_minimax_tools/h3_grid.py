# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""MiniMax H3 geometry: frame grid, canvas, guide positions and the until/sigma mapping.

Pure Python, no torch and no ComfyUI imports, so everything here is unit-testable offline. The constants
and the rounding rules mirror ComfyUI core (comfy_extras/nodes_minimax_h3.py, v0.48): frames live on the
17k+5 grid at 24 fps, the canvas is a multiple of 32 with a 768 short edge and a 768x1344 area cap, and
the audio latent runs at 40 ticks per second.
"""
from __future__ import annotations

import math
import re

FPS = 24
FRAME_BLOCK = 17          # frames per temporal block after the first clip
FRAME_BASE = 5            # frames of the first clip
TOKENS_PER_BLOCK = 5      # video latent frames per 17-frame block (1+4+4+4+4 pixel frames)
TOKENS_BASE = 2           # video latent frames of the first 5-frame clip
AUDIO_LATENT_FPS = 40
CANVAS_MULTIPLE = 32
BASE_SHORT_EDGE = 768
MAX_PIXELS = 768 * 1344
TRAINED_MIN_FRAMES = 124  # ~5.17 s
TRAINED_MAX_FRAMES = 362  # ~15.08 s
DEFAULT_SHIFT_VIDEO = 12.0
DEFAULT_SHIFT_AUDIO = 3.0

ASPECTS = {
    "21:9": (21, 9), "16:9": (16, 9), "3:2": (3, 2), "4:3": (4, 3), "1:1": (1, 1),
    "3:4": (3, 4), "2:3": (2, 3), "9:16": (9, 16), "9:21": (9, 21),
}
# Up to 768 the number is the short edge of the canvas. Above it the name is the delivery size the canvas stands for:
# both sides go to the grid of 32 (at 16:9, 1080 -> 1920x1088 and 2160 -> 3840x2176).
TIERS = {"final (768)": 768, "draft (480)": 480, "preview (384)": 384,
         "HD (1080)": 1080, "2K (1152)": 1152, "QHD (1440)": 1440, "4K (2160)": 2160}
ROUNDINGS = ("nearest", "up", "down")


# ───────────────────────────────────────────────────────────── frames
def is_valid_frame_count(n: int) -> bool:
    return n >= FRAME_BASE and n % FRAME_BLOCK == FRAME_BASE


def align_frame_count(n: int) -> int:
    """Round UP to the 17k+5 grid, as core does for a generation length."""
    n = max(FRAME_BASE, int(n))
    r = (n - FRAME_BASE) % FRAME_BLOCK
    return n if r == 0 else n + (FRAME_BLOCK - r)


def align_frame_count_down(n: int) -> int:
    """Round DOWN to the 17k+5 grid, as core does for reference videos and clip guides. 0 if n < 5."""
    n = int(n)
    if n < FRAME_BASE:
        return 0
    return n - ((n - FRAME_BASE) % FRAME_BLOCK)


def snap_frame_count(n: int, rounding: str = "nearest") -> int:
    up, down = align_frame_count(n), align_frame_count_down(n)
    if rounding == "up" or down == 0:
        return up
    if rounding == "down":
        return down
    return down if (n - down) < (up - n) else up


def frames_for_seconds(seconds: float, rounding: str = "nearest") -> int:
    return snap_frame_count(int(round(float(seconds) * FPS)), rounding)


def seconds_for_frames(frames: int) -> float:
    return frames / FPS


def duration_text(frames: int) -> str:
    """The S.SS value the official prompt guide asks for: effective duration with exactly two decimals."""
    return "%.2f" % (frames / FPS)


def video_latent_t(frames: int) -> int:
    return TOKENS_BASE if frames <= FRAME_BASE else ((frames - FRAME_BASE) // FRAME_BLOCK) * TOKENS_PER_BLOCK + TOKENS_BASE


def audio_ticks(frames: int) -> int:
    return int(round(frames / FPS * AUDIO_LATENT_FPS))


def legal_lengths(min_frames: int = TRAINED_MIN_FRAMES, max_frames: int = TRAINED_MAX_FRAMES):
    return [n for n in range(align_frame_count(min_frames), max_frames + 1, FRAME_BLOCK)]


# ───────────────────────────────────────────────────────────── canvas
def _round32(v: float) -> int:
    return max(CANVAS_MULTIPLE, int(round(v / CANVAS_MULTIPLE)) * CANVAS_MULTIPLE)


def _round32_half_up(v: float) -> int:
    return max(CANVAS_MULTIPLE, int(math.floor(v / CANVAS_MULTIPLE + 0.5)) * CANVAS_MULTIPLE)


def adapt_canvas(width: float, height: float, short_edge: int = BASE_SHORT_EDGE):
    """Canvas for an aspect ratio: `short_edge` short side, area cap scaled from 768x1344, multiples of 32.

    With short_edge=768 this is exactly core's adapt_canvas (16:9 -> 1344x768). Above 768 the canvas is a
    high-resolution size for the passes that run over an approved take: both sides of the named size go to the
    nearest multiple of 32, with no area cap (16:9 -> 1920x1088, 2048x1152, 2560x1440, 3840x2176).
    """
    ratio = float(width) / float(height)
    if ratio >= 1.0:
        nom_w, nom_h = short_edge * ratio, float(short_edge)
    else:
        nom_w, nom_h = float(short_edge), short_edge / ratio
    if short_edge > BASE_SHORT_EDGE:
        return _round32_half_up(nom_w), _round32_half_up(nom_h)
    cap = MAX_PIXELS * (short_edge / BASE_SHORT_EDGE) ** 2
    if nom_w * nom_h > cap:
        s = math.sqrt(cap / (nom_w * nom_h))
        nom_w, nom_h = nom_w * s, nom_h * s
    return _round32(nom_w), _round32(nom_h)


def canvas_for(aspect: str, short_edge: int = BASE_SHORT_EDGE):
    if aspect in ASPECTS:
        aw, ah = ASPECTS[aspect]
    else:
        m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*[:xX/]\s*(\d+(?:\.\d+)?)\s*", aspect or "")
        if not m:
            raise ValueError("aspect must look like 16:9, got %r" % (aspect,))
        aw, ah = float(m.group(1)), float(m.group(2))
    return adapt_canvas(aw, ah, short_edge)


def plan(seconds: float, aspect: str = "16:9", short_edge: int = BASE_SHORT_EDGE, rounding: str = "nearest") -> dict:
    """Everything a generation needs, from human units."""
    frames = frames_for_seconds(seconds, rounding)
    width, height = canvas_for(aspect, short_edge)
    notes = []
    if frames < TRAINED_MIN_FRAMES:
        notes.append("length %d is below the trained range (%d-%d frames)" % (frames, TRAINED_MIN_FRAMES, TRAINED_MAX_FRAMES))
    if frames > TRAINED_MAX_FRAMES:
        notes.append("length %d is above the trained range (%d-%d frames): use context windows or extend in stages"
                     % (frames, TRAINED_MIN_FRAMES, TRAINED_MAX_FRAMES))
    if short_edge > BASE_SHORT_EDGE:
        notes.append("above the model's native 768: a size for the high-resolution pass over an approved take; it takes more time and memory")
    return {
        "width": width, "height": height, "frames": frames, "seconds": frames / FPS,
        "duration_text": duration_text(frames), "video_latent_t": video_latent_t(frames),
        "audio_ticks": audio_ticks(frames), "megapixels": width * height / 1e6, "notes": notes,
    }


def describe_plan(p: dict) -> str:
    lines = [
        "%dx%d, %d frames @ %d fps = %s s" % (p["width"], p["height"], p["frames"], FPS, p["duration_text"]),
        "video latent frames: %d, audio ticks: %d, %.2f MP" % (p["video_latent_t"], p["audio_ticks"], p["megapixels"]),
    ]
    lines += ["note: " + n for n in p["notes"]]
    return "\n".join(lines)


# ───────────────────────────────────────────────────────────── guides
def last_guide_slot(frames: int) -> int:
    """Largest multiple of 17 that still starts a token inside the clip."""
    return ((frames - 1) // FRAME_BLOCK) * FRAME_BLOCK


def snap_guide_position(frame: int, frames: int) -> int:
    """Snap a guide anchor the way NKD MiniMax Guides does: nearest multiple of 17, clamped to the clip.

    Negative positions count from the end (-1 is the last frame). The last frame itself is a legal anchor
    and is never moved.
    """
    if frame < 0:
        frame = frames + frame
    frame = max(0, min(frames - 1, int(frame)))
    if frame == frames - 1:
        return frame
    snapped = int(round(frame / FRAME_BLOCK)) * FRAME_BLOCK
    return max(0, min(last_guide_slot(frames), snapped))


_TIME_TOKEN = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*(s|f)?\s*$", re.I)


def parse_guide_times(text: str, frames: int):
    """'0, 1.5, 3s, 72f, end' -> raw frame numbers. Bare numbers are seconds; 'f' marks frames."""
    out = []
    for tok in re.split(r"[,;\n]+", text or ""):
        tok = tok.strip()
        if not tok:
            continue
        low = tok.lower()
        if low in ("end", "last", "-1"):
            out.append(frames - 1)
            continue
        if low in ("start", "first"):
            out.append(0)
            continue
        m = _TIME_TOKEN.match(tok)
        if not m:
            raise ValueError("cannot read guide time %r (use seconds like 1.5, frames like 36f, or 'end')" % tok)
        val = float(m.group(1))
        frame = int(round(val)) if (m.group(2) or "").lower() == "f" else int(round(val * FPS))
        if frame < 0:
            frame = frames + frame
        out.append(max(0, min(frames - 1, frame)))
    return out


def guide_positions(text: str, frames: int, snap: bool = True, min_gap: int = FRAME_BLOCK):
    """Returns (positions, report_lines). Positions are sorted, unique and, when snapping, >= min_gap apart."""
    raw = parse_guide_times(text, frames)
    report, seen, out = [], set(), []
    for r in sorted(raw):
        p = snap_guide_position(r, frames) if snap else r
        if p in seen:
            report.append("frame %d snaps to %d, already used: dropped" % (r, p))
            continue
        if snap and out and p - out[-1] < min_gap and p != frames - 1:
            report.append("frame %d snaps to %d, closer than %d frames to %d: dropped" % (r, p, min_gap, out[-1]))
            continue
        seen.add(p)
        out.append(p)
        report.append("%.2f s (frame %d) -> frame %d (%.2f s)%s" % (r / FPS, r, p, p / FPS, "" if p == r else "  [snapped]"))
    return out, report


def keyframe_slots(frames: int, every_blocks: int = 2, include_last: bool = True):
    """Guide anchors for 'draft as guide': 0, 17*k, ... and optionally the last frame."""
    step = FRAME_BLOCK * max(1, int(every_blocks))
    out = list(range(0, last_guide_slot(frames) + 1, step))
    if include_last and (frames - 1) not in out:
        if out and (frames - 1) - out[-1] < FRAME_BLOCK and len(out) > 1:
            out.pop()
        out.append(frames - 1)
    return out


# ───────────────────────────────────────────────────────────── until <-> sigma
def until_to_sigma(until: float, shift: float = DEFAULT_SHIFT_VIDEO) -> float:
    """Sigma at which a guide released at `until` (fraction of sampling, 0..1) lets go.

    ComfyUI maps a schedule percent to sigma through the flow time shift:
    sigma = shift*t / (1 + (shift-1)*t) with t = 1 - percent.
    With shift 12: until 0.5 -> 0.923, until 0.9 -> 0.571.
    """
    t = 1.0 - max(0.0, min(1.0, float(until)))
    return shift * t / (1.0 + (shift - 1.0) * t)


def sigma_to_until(sigma: float, shift: float = DEFAULT_SHIFT_VIDEO) -> float:
    sigma = max(0.0, min(1.0, float(sigma)))
    t = sigma / (shift - (shift - 1.0) * sigma)
    return 1.0 - t


def steps_guided(until: float, sigmas, shift: float = DEFAULT_SHIFT_VIDEO):
    """How many steps of a sigma schedule run while the guide is still active.

    A step runs with the guide when its starting sigma is above the release sigma.
    Returns (guided_steps, total_steps, release_sigma).
    """
    sig = [float(s) for s in sigmas]
    total = max(0, len(sig) - 1)
    release = until_to_sigma(until, shift)
    if until >= 1.0:
        return total, total, 0.0
    guided = sum(1 for s in sig[:-1] if s > release + 1e-6)
    return guided, total, release
