# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Media helpers for MiniMax H3: conform video and audio to what the model wants, pick keyframes from a
draft, find fast-motion spans, and develop the decoded picture with the studio L* tone curve.

ComfyUI tensors: IMAGE is float [N, H, W, C] in 0..1; AUDIO is {"waveform": [B, C, T], "sample_rate": int}.
torch is imported inside the functions that need it, so the pure helpers stay testable without it.
"""
from __future__ import annotations

import math

from . import h3_grid as grid
from . import lanczos

FIT_MODES = ("crop (fill)", "pad (letterbox)", "stretch")
LENGTH_MODES = ("nearest", "trim down", "pad up (hold last frame)")
CHUNK = 16


# ───────────────────────────────────────────────────────────── video
def resample_indices(n_src: int, src_fps: float, dst_fps: float = grid.FPS):
    """Source frame index for every output frame when retiming to `dst_fps` without changing speed."""
    if n_src <= 0:
        return []
    if src_fps <= 0 or abs(src_fps - dst_fps) < 1e-3:
        return list(range(n_src))
    n_out = max(1, int(round(n_src * dst_fps / src_fps)))
    return [min(n_src - 1, int(math.floor(i * src_fps / dst_fps + 0.5))) for i in range(n_out)]


def fit_length(n: int, mode: str = "nearest", target_frames: int = 0) -> int:
    """Target frame count on the 17k+5 grid."""
    if target_frames > 0:
        return grid.align_frame_count(target_frames)
    rounding = {"nearest": "nearest", "trim down": "down", "pad up (hold last frame)": "up"}.get(mode, "nearest")
    return grid.snap_frame_count(n, rounding)


def _resize_frames(images, width: int, height: int, fit: str):
    import torch
    import torch.nn.functional as F

    n, h, w, c = images.shape
    if (w, h) == (width, height):
        return images
    out = []
    for i in range(0, n, CHUNK):
        x = images[i:i + CHUNK].movedim(-1, 1).float()
        if fit == "stretch":
            x = _interp(x, height, width)
        elif fit == "pad (letterbox)":
            s = min(width / w, height / h)
            nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
            x = _interp(x, nh, nw)
            canvas = torch.zeros((x.shape[0], c, height, width), dtype=x.dtype, device=x.device)
            ox, oy = (width - nw) // 2, (height - nh) // 2
            canvas[:, :, oy:oy + nh, ox:ox + nw] = x
            x = canvas
        else:
            s = max(width / w, height / h)
            nw, nh = max(width, int(round(w * s))), max(height, int(round(h * s)))
            x = _interp(x, nh, nw)
            ox, oy = (nw - width) // 2, (nh - height) // 2
            x = x[:, :, oy:oy + height, ox:ox + width]
        out.append(x.clamp(0.0, 1.0).movedim(1, -1))
    return torch.cat(out, dim=0)


def _interp(x, height: int, width: int):
    """Lanczos, both ways: enlarging is plain interpolation (never an upscale model), shrinking widens the kernel."""
    return lanczos.resize(x, width, height)


def conform_video(images, src_fps: float = 24.0, length_mode: str = "nearest", target_frames: int = 0,
                  width: int = 0, height: int = 0, fit: str = "crop (fill)", short_edge: int = grid.BASE_SHORT_EDGE,
                  resize: bool = True):
    """Retime to 24 fps, put the length on the 17k+5 grid, and resize to a legal canvas.

    width/height 0 -> the canvas is derived from the clip's own aspect and `short_edge`.
    Returns (images, info dict).
    """
    import torch

    if images is None or images.ndim != 4:
        raise ValueError("conform_video expects an IMAGE batch [N, H, W, C]")
    n_src, h_src, w_src = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
    idx = resample_indices(n_src, src_fps)
    retimed = len(idx) != n_src or idx != list(range(n_src))
    n = len(idx)
    target = fit_length(n, length_mode, target_frames)
    held = 0
    if n > target:
        idx = idx[:target]
    elif n < target:
        held = target - n
        idx = idx + [idx[-1]] * held
    if retimed or len(idx) != n_src:
        images = images.index_select(0, torch.tensor(idx, dtype=torch.long, device=images.device))
    if width > 0 and height > 0:
        cw, ch = grid._round32(width), grid._round32(height)
    else:
        cw, ch = grid.adapt_canvas(w_src, h_src, short_edge)
    if resize:
        images = _resize_frames(images, cw, ch, fit)
    else:
        cw, ch = w_src, h_src
    info = {"frames": target, "width": cw, "height": ch, "seconds": target / grid.FPS, "source_frames": n_src,
            "source_fps": src_fps, "retimed": retimed, "trimmed": max(0, n - target), "held": held,
            "source_size": (w_src, h_src)}
    return images, info


def describe_conform(info: dict) -> str:
    lines = ["%d frames %dx%d @ %.3g fps  ->  %d frames %dx%d @ 24 fps (%s s)" % (
        info["source_frames"], info["source_size"][0], info["source_size"][1], info["source_fps"],
        info["frames"], info["width"], info["height"], grid.duration_text(info["frames"]))]
    if info["retimed"]:
        lines.append("retimed to 24 fps by frame selection (speed unchanged)")
    if info["trimmed"]:
        lines.append("trimmed %d frame(s) from the end to land on 17k+5" % info["trimmed"])
    if info["held"]:
        lines.append("held the last frame for %d frame(s) to land on 17k+5" % info["held"])
    if info["frames"] < 5:
        lines.append("warning: fewer than 5 frames")
    return "\n".join(lines)


def pick_frames(images, positions, target_frames: int = 0):
    """Frames of `images` at the given positions of a `target_frames`-long clip (time-proportional when the
    draft has a different length). Returns (batch, source indices)."""
    import torch

    n = int(images.shape[0])
    target_frames = target_frames or n
    src = []
    for p in positions:
        if p < 0:
            p = target_frames + p
        t = 0.0 if target_frames <= 1 else p / (target_frames - 1)
        src.append(max(0, min(n - 1, int(round(t * (n - 1))))))
    if not src:
        raise ValueError("no keyframe positions")
    return images.index_select(0, torch.tensor(src, dtype=torch.long, device=images.device)), src


# ───────────────────────────────────────────────────────────── audio
def audio_seconds(audio) -> float:
    return audio["waveform"].shape[-1] / float(audio["sample_rate"])


def conform_audio(audio, frames: int = 0, lead_silence: float = 0.0, tail_silence: float = 0.0, fade_out_ms: float = 30.0):
    """Fit an AUDIO to a clip.

    frames == 0: the clip is sized for the audio (lead + audio + tail, rounded UP to 17k+5) and the audio is
    padded with silence to exactly that length. frames > 0: the audio is padded or trimmed (with a short
    fade) to that clip. Returns (audio, info).
    """
    import torch

    wave, sr = audio["waveform"], int(audio["sample_rate"])
    if wave.ndim == 2:
        wave = wave.unsqueeze(0)
    lead = int(round(max(0.0, lead_silence) * sr))
    tail = int(round(max(0.0, tail_silence) * sr))
    content = lead + wave.shape[-1] + tail
    if frames > 0:
        frames = grid.align_frame_count(frames)
    else:
        frames = grid.align_frame_count(int(math.ceil(content / sr * grid.FPS - 1e-6)))
    target = int(round(frames / grid.FPS * sr))
    parts = []
    if lead:
        parts.append(torch.zeros(wave.shape[:-1] + (lead,), dtype=wave.dtype, device=wave.device))
    parts.append(wave)
    out = torch.cat(parts, dim=-1) if len(parts) > 1 else wave
    trimmed = 0
    if out.shape[-1] > target:
        trimmed = out.shape[-1] - target
        out = out[..., :target].clone()
        fade = min(target, int(round(max(0.0, fade_out_ms) / 1000.0 * sr)))
        if fade > 1:
            out[..., -fade:] *= torch.linspace(1.0, 0.0, fade, dtype=out.dtype, device=out.device)
    elif out.shape[-1] < target:
        out = torch.cat([out, torch.zeros(out.shape[:-1] + (target - out.shape[-1],), dtype=out.dtype, device=out.device)], dim=-1)
    info = {"frames": frames, "seconds": frames / grid.FPS, "sample_rate": sr, "source_seconds": wave.shape[-1] / sr,
            "lead": lead / sr, "trimmed_seconds": trimmed / sr, "padded_seconds": max(0, target - lead - wave.shape[-1]) / sr}
    return {"waveform": out, "sample_rate": sr}, info


def describe_audio(info: dict) -> str:
    lines = ["%.2f s of audio -> clip of %d frames (%s s)" % (info["source_seconds"], info["frames"], grid.duration_text(info["frames"]))]
    if info["lead"]:
        lines.append("%.2f s of silence added before the audio" % info["lead"])
    if info["trimmed_seconds"] > 0:
        lines.append("warning: %.2f s cut from the end (the clip is shorter than the audio)" % info["trimmed_seconds"])
    elif info["padded_seconds"] > 0:
        lines.append("%.2f s of silence added after the audio" % info["padded_seconds"])
    if info["frames"] > grid.TRAINED_MAX_FRAMES:
        lines.append("warning: %d frames is above the trained range (%d): split the line or extend in stages" % (info["frames"], grid.TRAINED_MAX_FRAMES))
    return "\n".join(lines)


# ───────────────────────────────────────────────────────────── motion spans
def motion_energy(images, blocks: int = 8, top_fraction: float = 0.1, work_short: int = 96):
    """Per-frame motion energy in 0..1: the mean of the most-changing image blocks between consecutive frames.

    Looking at the top blocks (not the frame average) lets a fast hand or prop register even when most of
    the frame is still. energy[0] is 0.
    """
    import torch
    import torch.nn.functional as F

    n, h, w, _ = images.shape
    if n < 2:
        return [0.0] * int(n)
    s = work_short / min(h, w)
    th, tw = max(blocks, int(round(h * s))), max(blocks, int(round(w * s)))
    weights = torch.tensor([0.2126, 0.7152, 0.0722], dtype=torch.float32, device=images.device)
    out, prev = [0.0], None
    k = max(1, int(round(blocks * blocks * top_fraction)))
    for i in range(0, n, CHUNK):
        x = images[i:i + CHUNK][..., :3].float()
        luma = (x * weights).sum(-1, keepdim=False).unsqueeze(1)
        luma = F.interpolate(luma, size=(th, tw), mode="area")
        seq = luma if prev is None else torch.cat([prev, luma], dim=0)
        diff = (seq[1:] - seq[:-1]).abs()
        if diff.shape[0]:
            pooled = F.adaptive_avg_pool2d(diff, (blocks, blocks)).flatten(1)
            top = pooled.topk(k, dim=1).values.mean(dim=1)
            out += [float(v) for v in top.cpu()]
        prev = luma[-1:]
    return out


def spans_from_energy(energy, threshold: float, min_len: int = 4, pad: int = 4, merge_gap: int = 8):
    """Inclusive (start, end) frame spans where energy stays above threshold.

    Runs shorter than `min_len` are ignored, the rest are widened by `pad` frames on each side and merged
    when closer than `merge_gap`.
    """
    n = len(energy)
    runs, start = [], None
    for i, e in enumerate(energy):
        if e > threshold and start is None:
            start = i
        elif e <= threshold and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, n - 1))
    runs = [(a, b) for a, b in runs if b - a + 1 >= max(1, min_len)]
    spans = []
    for a, b in runs:
        a, b = max(0, a - pad), min(n - 1, b + pad)
        if spans and a - spans[-1][1] <= merge_gap:
            spans[-1] = (spans[-1][0], max(spans[-1][1], b))
        else:
            spans.append((a, b))
    return spans


def relative_threshold(energy, multiplier: float = 2.5, floor: float = 0.02) -> float:
    vals = sorted(e for e in energy[1:])
    if not vals:
        return floor
    median = vals[len(vals) // 2]
    return max(floor, median * multiplier)


def peak_gate(energy, floor: float = 0.08, ratio: float = 0.55) -> float:
    """Threshold that follows the clip: a share of its own peak motion, never below `floor`.

    A fixed number suits one clip and misses the next (a tram passing the lens peaks at 0.15, a smeared whip pan at
    0.26); what is fast is what stands out in this clip. The floor keeps a calm clip from being marked at all.
    """
    peak = max(energy) if energy else 0.0
    return max(float(floor), float(ratio) * float(peak))


SLOT_FRAMES = 4          # frames one H3 latent step covers: a redrawn frame is held this long on the slowed clock


def slowed_frames(spans, total_frames: int, every: int = 1, context: int = 12) -> int:
    """Length of the slowed clip a De-RoPE pass builds for these spans (frames, before snapping to the 17k+5 grid).

    Each drawing is held one latent slot (4 frames) and there is one drawing per `every` source frames; `context`
    untouched frames ride along at real time on each side of a stretch, as far as the clip has them.
    """
    every = max(1, int(every))
    total = 0
    spans = sorted((max(0, a), min(total_frames - 1, b)) for a, b in spans if b >= a)
    for i, (a, b) in enumerate(spans):
        drawings = -(-(b - a + 1) // every)
        before = min(context, a - (spans[i - 1][1] + 1 if i else 0))
        after = min(context, (spans[i + 1][0] if i + 1 < len(spans) else total_frames) - 1 - b)
        if i:                                   # two stretches closer than 2 x context share the frames between them
            before = min(before, max(0, a - spans[i - 1][1] - 1 - context))
        total += drawings * SLOT_FRAMES + max(0, before) + max(0, after)
    return total


def split_passes(spans, total_frames: int, every: int = 1, context: int = 12, max_frames: int = 362):
    """Group the spans into passes whose slowed clip stays inside the model's trained length.

    A stretch too long for one pass is cut into equal parts. Returns a list of span lists, in clip order; run them
    one after another, each pass starting from the frames the previous one returned.
    """
    every = max(1, int(every))
    room = max(SLOT_FRAMES, max_frames - 2 * context)
    longest = max(1, (room // SLOT_FRAMES) * every)            # source frames one pass can redraw in a single stretch
    pieces = []
    for a, b in sorted(spans):
        n = b - a + 1
        parts = -(-n // longest)
        size = -(-n // parts)
        pieces += [(s, min(b, s + size - 1)) for s in range(a, b + 1, size)]
    passes, current = [], []
    for piece in pieces:
        if current and slowed_frames(current + [piece], total_frames, every, context) > max_frames:
            passes.append(current)
            current = []
        current.append(piece)
    if current:
        passes.append(current)
    return passes


def clip_passes(total_frames: int, parts: int = 0, every: int = 1, context: int = 12, max_frames: int = 362):
    """The whole clip as slowed passes of one stretch each: as few as fit the trained length (parts = 0), or `parts` equal ones.

    Returns a list of span lists, like split_passes. Asking for fewer parts than fit is allowed (the caller reports the length).
    """
    total_frames = max(1, int(total_frames))
    needed = len(split_passes([(0, total_frames - 1)], total_frames, every, context, max_frames))
    count = min(total_frames, max(1, int(parts) if parts and parts > 0 else needed))
    edges = [int(round(i * total_frames / float(count))) for i in range(count + 1)]
    return [[(edges[i], edges[i + 1] - 1)] for i in range(count) if edges[i + 1] > edges[i]]


def spans_cover(spans, total_frames: int):
    """One flag per frame: True where a span covers it."""
    flags = [False] * max(0, int(total_frames))
    for a, b in spans:
        for i in range(max(0, a), min(len(flags) - 1, b) + 1):
            flags[i] = True
    return flags


def format_spans(spans, base: int = 0) -> str:
    return ", ".join("%d-%d" % (a + base, b + base) for a, b in spans)


def parse_spans(text: str):
    out = []
    for tok in (text or "").replace(";", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        a, _, b = tok.partition("-")
        out.append((int(a), int(b or a)))
    return out


def energy_plot(energy, threshold: float, spans, width: int = 1024, height: int = 256):
    """A small chart as an IMAGE [1, H, W, 3]: bars per frame, amber inside spans, a line at the threshold."""
    import torch

    img = torch.zeros((height, width, 3), dtype=torch.float32)
    img[...] = torch.tensor([0.055, 0.082, 0.114])
    n = len(energy)
    if n == 0:
        return img.unsqueeze(0)
    top = max(max(energy), threshold * 1.5, 1e-6)
    inside = [False] * n
    for a, b in spans:
        for i in range(a, min(n, b + 1)):
            inside[i] = True
    teal, amber = torch.tensor([0.247, 0.839, 0.784]), torch.tensor([0.949, 0.659, 0.235])
    for x in range(width):
        i = min(n - 1, int(x * n / width))
        bar = int(round((height - 8) * min(1.0, energy[i] / top)))
        if inside[i]:
            img[:, x] = img[:, x] * 0.6 + amber * 0.08
        if bar > 0:
            img[height - bar:, x] = amber if inside[i] else teal
    ty = height - int(round((height - 8) * min(1.0, threshold / top)))
    img[max(0, ty - 1):ty + 1, :] = 0.9
    return img.unsqueeze(0)


# ───────────────────────────────────────────────────────────── develop (L* tone curve)
# Decoded L* -> developed L*. MiniMax H3's VAE decodes with crushed shadows and clipped highlights; this
# curve (studio curve v3) lifts the toe and opens the midtones while keeping a* and b* untouched.
DEVELOP_V3 = ((0.0, 7.0), (3.0, 13.0), (13.0, 28.0), (25.0, 37.0), (50.0, 57.0), (75.0, 80.0), (87.0, 90.5), (89.0, 93.0), (100.0, 100.0))
DEVELOP_V2 = ((0.0, 7.0), (3.0, 13.0), (13.0, 31.0), (25.0, 44.0), (50.0, 66.0), (75.0, 84.0), (87.0, 90.5), (89.0, 93.0), (100.0, 100.0))
DEVELOP_CURVES = {"v3 (default)": DEVELOP_V3, "v2 (brighter mids)": DEVELOP_V2}


def _sign(v: float) -> int:
    return (v > 0) - (v < 0)


def pchip_slopes(xs, ys):
    """Fritsch-Carlson slopes of the monotone cubic interpolant (same scheme as SciPy's PchipInterpolator)."""
    n = len(xs)
    if n < 2:
        raise ValueError("a curve needs at least two points")
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    if any(v <= 0 for v in h):
        raise ValueError("curve x values must be strictly increasing")
    m = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    if n == 2:
        return [m[0], m[0]]
    d = [0.0] * n
    for i in range(1, n - 1):
        if _sign(m[i - 1]) != _sign(m[i]) or m[i - 1] == 0 or m[i] == 0:
            d[i] = 0.0
        else:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            d[i] = (w1 + w2) / (w1 / m[i - 1] + w2 / m[i])

    def edge(h0, h1, m0, m1):
        v = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)
        if _sign(v) != _sign(m0):
            return 0.0
        if _sign(m0) != _sign(m1) and abs(v) > 3 * abs(m0):
            return 3 * m0
        return v

    d[0] = edge(h[0], h[1], m[0], m[1])
    d[-1] = edge(h[-1], h[-2], m[-1], m[-2])
    return d


def pchip_eval(xs, ys, x: float, slopes=None) -> float:
    d = slopes or pchip_slopes(xs, ys)
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    h = xs[lo + 1] - xs[lo]
    t = (x - xs[lo]) / h
    t2, t3 = t * t, t * t * t
    return ((2 * t3 - 3 * t2 + 1) * ys[lo] + (t3 - 2 * t2 + t) * h * d[lo]
            + (-2 * t3 + 3 * t2) * ys[lo + 1] + (t3 - t2) * h * d[lo + 1])


def tone_lut(points=DEVELOP_V3, size: int = 1025):
    """L* (0..100) -> developed L*, sampled at `size` evenly spaced values."""
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    d = pchip_slopes(xs, ys)
    return [pchip_eval(xs, ys, 100.0 * i / (size - 1), d) for i in range(size)]


def parse_curve(text: str):
    """'0:7, 3:13, 13:28, ...' -> ((0, 7), (3, 13), ...), sorted by input L*."""
    pts = []
    for tok in (text or "").replace(";", ",").replace("\n", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        a, sep, b = tok.partition(":")
        if not sep:
            raise ValueError("curve points are written in:out, e.g. 0:7, 50:57, 100:100 (got %r)" % tok)
        pts.append((float(a), float(b)))
    pts.sort()
    if len(pts) < 2:
        raise ValueError("a curve needs at least two points")
    return tuple(pts)


_M_RGB2XYZ = ((0.4124564, 0.3575761, 0.1804375), (0.2126729, 0.7151522, 0.0721750), (0.0193339, 0.1191920, 0.9503041))
_M_XYZ2RGB = ((3.2404542, -1.5371385, -0.4985314), (-0.9692660, 1.8760108, 0.0415560), (0.0556434, -0.2040259, 1.0572252))
_WHITE = (0.95047, 1.0, 1.08883)
_EPS, _KAPPA = 216.0 / 24389.0, 24389.0 / 27.0


def rgb_to_lab(rgb):
    """sRGB (0..1, [..., 3]) -> CIE L*a*b* (D65)."""
    import torch

    rgb = rgb.clamp(0.0, 1.0)
    lin = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    m = torch.tensor(_M_RGB2XYZ, dtype=lin.dtype, device=lin.device)
    xyz = lin @ m.T / torch.tensor(_WHITE, dtype=lin.dtype, device=lin.device)
    f = torch.where(xyz > _EPS, xyz.clamp_min(1e-12) ** (1.0 / 3.0), (_KAPPA * xyz + 16.0) / 116.0)
    return torch.stack([116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])], dim=-1)


def lab_to_rgb(lab):
    import torch

    fy = (lab[..., 0] + 16.0) / 116.0
    fx, fz = fy + lab[..., 1] / 500.0, fy - lab[..., 2] / 200.0
    f = torch.stack([fx, fy, fz], dim=-1)
    f3 = f ** 3
    xyz = torch.where(f3 > _EPS, f3, (116.0 * f - 16.0) / _KAPPA) * torch.tensor(_WHITE, dtype=lab.dtype, device=lab.device)
    lin = (xyz @ torch.tensor(_M_XYZ2RGB, dtype=lab.dtype, device=lab.device).T).clamp(0.0, 1.0)
    return torch.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin.clamp_min(1e-12) ** (1.0 / 2.4) - 0.055).clamp(0.0, 1.0)


# Shadows and highlights move L* by up to this much; their weights peak at L* 25 and 75 and vanish at black and white.
_ZONE_RANGE = 20.0
_ZONE_NORM = 256.0 / 27.0
_WB_STOPS = 0.3


def _srgb_to_linear(rgb):
    import torch
    return torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(lin):
    import torch
    lin = lin.clamp(0.0, 1.0)
    return torch.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin.clamp_min(1e-12) ** (1.0 / 2.4) - 0.055)


def white_balance_gains(temperature: float = 0.0, tint: float = 0.0):
    """Linear-light R, G, B gains. temperature > 0 warms (more red, less blue), tint > 0 goes to magenta
    (less green). The gains are scaled so a neutral grey keeps its luminance."""
    r = 2.0 ** (_WB_STOPS * temperature)
    b = 2.0 ** (-_WB_STOPS * temperature)
    g = 2.0 ** (-_WB_STOPS * tint)
    luma = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    return r / luma, g / luma, b / luma


def contrast_l(l, contrast: float):
    """An S-curve on L* around mid grey that never clips: black stays black and white stays white.
    The slope at mid grey is 1 + 2 * contrast for positive values and its inverse for negative ones."""
    if not contrast:
        return l
    k = 2.0 * min(1.0, abs(contrast))
    t = (l / 100.0).clamp(0.0, 1.0) * 2.0 - 1.0
    t = t * (1.0 + k) / (1.0 + k * t.abs()) if contrast > 0 else t / (1.0 + k - k * t.abs())
    return (0.5 + 0.5 * t) * 100.0


def zones_l(l, shadows: float = 0.0, highlights: float = 0.0):
    """Lift or lower the shadows and the highlights separately, leaving pure black and pure white in place."""
    if not shadows and not highlights:
        return l
    t = (l / 100.0).clamp(0.0, 1.0)
    out = l
    if shadows:
        out = out + shadows * _ZONE_RANGE * _ZONE_NORM * t * (1.0 - t) ** 3
    if highlights:
        out = out + highlights * _ZONE_RANGE * _ZONE_NORM * t ** 3 * (1.0 - t)
    return out.clamp(0.0, 100.0)


def develop(images, points=DEVELOP_V3, strength: float = 1.0, exposure: float = 0.0, contrast: float = 0.0, shadows: float = 0.0,
            highlights: float = 0.0, saturation: float = 1.0, temperature: float = 0.0, tint: float = 0.0):
    """Develop an IMAGE batch. In this order: white balance and exposure in linear light, the L* tone curve
    (`points`, blended by `strength`; None = no curve), contrast, shadows and highlights on L*, then saturation
    on a* and b*. With everything at its neutral value the batch is returned untouched."""
    import torch

    curve = points is not None and strength > 0
    linear = bool(exposure or temperature or tint)
    lab_stage = bool(curve or contrast or shadows or highlights or saturation != 1.0)
    if not linear and not lab_stage:
        return images
    lut = torch.tensor(tone_lut(points), dtype=torch.float32) if curve else None
    gains = [g * 2.0 ** exposure for g in white_balance_gains(temperature, tint)]
    out = []
    for i in range(0, images.shape[0], CHUNK):
        x = images[i:i + CHUNK].float()
        rgb, rest = x[..., :3].clamp(0.0, 1.0), x[..., 3:]
        if linear:
            rgb = _linear_to_srgb(_srgb_to_linear(rgb) * torch.tensor(gains, dtype=rgb.dtype, device=rgb.device))
        if lab_stage:
            lab = rgb_to_lab(rgb)
            l, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
            if curve:
                pos = l.clamp(0.0, 100.0) / 100.0 * (lut.numel() - 1)
                lo = pos.floor().long().clamp(0, lut.numel() - 2)
                frac = pos - lo
                table = lut.to(lab.device)
                l = l + (table[lo] * (1.0 - frac) + table[lo + 1] * frac - l) * min(1.0, strength)
            l = zones_l(contrast_l(l, contrast), shadows, highlights)
            if saturation != 1.0:
                a, b = a * saturation, b * saturation
            rgb = lab_to_rgb(torch.stack([l, a, b], dim=-1))
        out.append(torch.cat([rgb, rest], dim=-1) if rest.shape[-1] else rgb)
    return torch.cat(out, dim=0).to(images.dtype)


# ───────────────────────────────────────────────────────────── LUTs (.cube)
class CubeLUT:
    """A parsed .cube file: `size` points per axis, `dims` 1 or 3, the input domain and the rows as r, g, b triples.
    In a 3D cube the red index changes fastest, then green, then blue (the .cube convention)."""

    def __init__(self, size, dims, rows, domain_min=(0.0, 0.0, 0.0), domain_max=(1.0, 1.0, 1.0), title=""):
        self.size, self.dims, self.rows = size, dims, rows
        self.domain_min, self.domain_max, self.title = tuple(domain_min), tuple(domain_max), title

    def text(self) -> str:
        kind = "3D %dx%dx%d" % (self.size, self.size, self.size) if self.dims == 3 else "1D, %d points" % self.size
        return "LUT %s%s" % (kind, (" '%s'" % self.title) if self.title else "")


def parse_cube(text: str) -> CubeLUT:
    """Read the text of a .cube LUT (Resolve / Adobe flavour): TITLE, LUT_1D_SIZE or LUT_3D_SIZE, DOMAIN_MIN, DOMAIN_MAX, rows."""
    size, dims, title = 0, 0, ""
    lo, hi = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
    rows = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        head = line.split(None, 1)
        key = head[0].upper()
        if key == "TITLE":
            title = head[1].strip().strip('"') if len(head) > 1 else ""
        elif key in ("LUT_3D_SIZE", "LUT_1D_SIZE"):
            size, dims = int(float(head[1])), 3 if key == "LUT_3D_SIZE" else 1
        elif key == "DOMAIN_MIN":
            lo = tuple(float(v) for v in head[1].split()[:3])
        elif key == "DOMAIN_MAX":
            hi = tuple(float(v) for v in head[1].split()[:3])
        elif key == "LUT_3D_INPUT_RANGE" or key == "LUT_1D_INPUT_RANGE":
            a, b = (float(v) for v in head[1].split()[:2])
            lo, hi = (a, a, a), (b, b, b)
        elif key[0] in "+-.0123456789":
            parts = line.split()
            if len(parts) < 3:
                raise ValueError("a .cube row needs three numbers (got %r)" % line)
            rows.append((float(parts[0]), float(parts[1]), float(parts[2])))
        # any other keyword is ignored, as the format asks readers to do
    if not size:
        raise ValueError("this is not a .cube LUT: no LUT_3D_SIZE or LUT_1D_SIZE line")
    expected = size ** 3 if dims == 3 else size
    if len(rows) != expected:
        raise ValueError("the .cube file says %d rows but has %d" % (expected, len(rows)))
    if any(h <= l for l, h in zip(lo, hi)):
        raise ValueError("the .cube domain is empty: DOMAIN_MAX must be above DOMAIN_MIN")
    return CubeLUT(size, dims, rows, lo, hi, title)


_LUT_CACHE = {}


def load_cube(path: str) -> CubeLUT:
    """parse_cube on a file, cached until the file changes."""
    import os

    stamp = (os.path.getmtime(path), os.path.getsize(path))
    hit = _LUT_CACHE.get(path)
    if hit and hit[0] == stamp:
        return hit[1]
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        lut = parse_cube(fh.read())
    _LUT_CACHE[path] = (stamp, lut)
    return lut


def identity_cube(size: int = 17) -> str:
    """The text of a .cube that changes nothing: a template to build a look on, and what the tests use."""
    lines = ['TITLE "identity"', "LUT_3D_SIZE %d" % size]
    n = size - 1
    for b in range(size):
        for g in range(size):
            for r in range(size):
                lines.append("%.6f %.6f %.6f" % (r / n, g / n, b / n))
    return "\n".join(lines) + "\n"


def apply_lut(images, lut: CubeLUT, strength: float = 1.0):
    """Apply a .cube LUT to an IMAGE batch (trilinear for 3D, linear for 1D), blended by strength. The LUT is
    applied to the picture as it is, so it should be one made for display-referred sRGB / Rec.709 input."""
    import torch
    import torch.nn.functional as F

    if strength <= 0:
        return images
    lo = torch.tensor(lut.domain_min, dtype=torch.float32)
    span = torch.tensor(lut.domain_max, dtype=torch.float32) - lo
    table = torch.tensor(lut.rows, dtype=torch.float32)
    out = []
    for i in range(0, images.shape[0], CHUNK):
        x = images[i:i + CHUNK].float()
        rgb, rest = x[..., :3], x[..., 3:]
        dev = rgb.device
        pos = ((rgb - lo.to(dev)) / span.to(dev)).clamp(0.0, 1.0)
        if lut.dims == 3:
            n = lut.size
            volume = table.to(dev).view(n, n, n, 3).permute(3, 0, 1, 2).unsqueeze(0)       # [1, 3, B, G, R]
            graded = F.grid_sample(volume, (pos * 2.0 - 1.0).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)
            graded = graded[0].permute(1, 2, 3, 0)                                          # [F, H, W, 3]
        else:
            p = pos * (lut.size - 1)
            i0 = p.floor().long().clamp(0, lut.size - 2)
            frac = p - i0
            t = table.to(dev)
            graded = torch.stack([t[i0[..., c], c] * (1.0 - frac[..., c]) + t[i0[..., c] + 1, c] * frac[..., c] for c in range(3)], dim=-1)
        graded = rgb + (graded - rgb) * min(1.0, strength)
        graded = graded.clamp(0.0, 1.0)
        out.append(torch.cat([graded, rest], dim=-1) if rest.shape[-1] else graded)
    return torch.cat(out, dim=0).to(images.dtype)
