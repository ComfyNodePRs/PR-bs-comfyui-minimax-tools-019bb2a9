# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""A steady crop that follows a moving subject, and its exact way back.

The window is placed from a per-frame mask (a face, a head, a person, a sign, any tracked object): one box per
frame, the gaps filled, and the path smoothed in time, so the frame-to-frame trembling of a detector never
reaches the crop. What the model receives is a subject that sits still in a window of one fixed shape (a
square, or any other proportion); what comes back is pasted through the same per-frame windows, so the result
lands on the pixels it came from.

A window is (centre x, centre y, side): `side` is its longest side in source pixels. Its shape is the pair
`aspect` = (width, height) as fractions of that side, (1, 1) for a square, the same for the whole clip.

The path helpers are plain Python; the image helpers use torch, imported where it is needed.
"""
from __future__ import annotations

import math

from . import lanczos

CHUNK = 8
SCALE_FOLLOW, SCALE_FIXED = "follow the subject's size (smoothly)", "fixed size"
SCALE_MODES = (SCALE_FOLLOW, SCALE_FIXED)
TRACK_TYPE = "BS_H3_TRACK"
SQUARE = (1.0, 1.0)
ASPECTS = ("1:1", "4:5", "3:4", "2:3", "9:16", "5:4", "4:3", "3:2", "16:9", "21:9")
ASPECT_AUTO = "from the mask"


# ───────────────────────────────────────────────────────────── the window's shape
def aspect_ratio(text) -> float:
    """'3:4' -> 0.75 (width over height)."""
    a, _, b = str(text).partition(":")
    return float(a) / float(b or 1.0)


def aspect_factors(ratio: float):
    """Width and height of a window as fractions of its longest side."""
    ratio = max(1e-3, float(ratio))
    return (min(1.0, ratio), min(1.0, 1.0 / ratio))


def pick_aspect(boxes) -> str:
    """The listed proportion closest to the subject's own (the median of its boxes)."""
    ratios = sorted((b[2] - b[0]) / max(1.0, b[3] - b[1]) for b in boxes if b is not None)
    if not ratios:
        return ASPECTS[0]
    middle = math.log(max(1e-3, ratios[len(ratios) // 2]))
    return min(ASPECTS, key=lambda name: abs(math.log(aspect_ratio(name)) - middle))


def crop_dims(long_side: int, ratio: float, multiple: int = 32):
    """(width, height) of a crop whose longest side is `long_side`, both on the multiple."""
    long_side = max(multiple, int(long_side / float(multiple) + 0.5) * multiple)
    short = max(multiple, int(long_side * min(ratio, 1.0 / ratio) / multiple + 0.5) * multiple)
    return (long_side, short) if ratio >= 1.0 else (short, long_side)


def _wh(size):
    """(width, height) from a side or a (width, height) pair."""
    return (int(size), int(size)) if isinstance(size, (int, float)) else (int(size[0]), int(size[1]))


# ───────────────────────────────────────────────────────────── the path
def fill_gaps(values):
    """Fill the None entries of a list: straight lines between known neighbours, the nearest value at the ends."""
    known = [i for i, v in enumerate(values) if v is not None]
    if not known:
        raise ValueError("the mask is empty on every frame: there is nothing to follow")
    out = [float(v) if v is not None else 0.0 for v in values]
    for i in range(known[0]):
        out[i] = out[known[0]]
    for i in range(known[-1] + 1, len(out)):
        out[i] = out[known[-1]]
    for a, b in zip(known, known[1:]):
        for i in range(a + 1, b):
            t = (i - a) / (b - a)
            out[i] = out[a] + (out[b] - out[a]) * t
    return out


def smooth_series(values, sigma: float):
    """Gaussian smoothing in time with no lag: every frame looks the same distance back and ahead.

    Each value is read off a straight line fitted to its neighbours with gaussian weights. In the middle of
    the clip that is the plain weighted mean; at the ends, where one side is missing, the fitted slope keeps a
    subject that is already moving from being held back, without leaning on the first or last frame alone.
    """
    n = len(values)
    if n < 2 or sigma <= 0:
        return [float(v) for v in values]
    radius = max(1, int(math.ceil(3.0 * sigma)))
    weight = [math.exp(-0.5 * (k / sigma) ** 2) for k in range(radius + 1)]
    out = []
    for i in range(n):
        s0 = s1 = s2 = t0 = t1 = 0.0
        for j in range(max(0, i - radius), min(n - 1, i + radius) + 1):
            d = j - i
            w = weight[abs(d)]
            s0 += w; s1 += w * d; s2 += w * d * d
            t0 += w * values[j]; t1 += w * d * values[j]
        det = s0 * s2 - s1 * s1
        out.append((s2 * t0 - s1 * t1) / det if det > 1e-9 * s0 * s0 else t0 / s0)
    return out


def plan_path(boxes, width: int, height: int, padding: float = 1.8, smooth: float = 6.0, scale: str = SCALE_FIXED,
              offset_x: float = 0.0, offset_y: float = 0.0, aspect=SQUARE, inside: bool = True):
    """The window of every frame, as (centre x, centre y, side) in source pixels; side is its longest side.

    boxes: one (x0, y0, x1, y1) per frame, or None where the subject was not found.
    padding: size of the window as a multiple of the subject's (on the side that fills the window first).
    aspect: the window's (width, height) as fractions of its side.
    smooth: sigma, in frames, of the smoothing of the centre. The size is smoothed twice as much.
    scale: 'fixed size' keeps one side for the whole clip (the largest the subject needs); 'follow' lets it
           breathe slowly with the subject.
    offset_x / offset_y: move the window by this fraction of the subject's size (negative y is up).
    inside: True keeps the window inside the frame (it is capped at the largest one of its shape the frame holds
            and stops at the edges). False lets it follow a subject that leaves the frame: its centre is free and
            what falls outside the picture is filled in by crop_frames.
    """
    ax, ay = aspect
    cx = fill_gaps([None if b is None else 0.5 * (b[0] + b[2]) for b in boxes])
    cy = fill_gaps([None if b is None else 0.5 * (b[1] + b[3]) for b in boxes])
    ext = fill_gaps([None if b is None else max((b[2] - b[0]) / ax, (b[3] - b[1]) / ay, 1.0) for b in boxes])
    cx = [c + offset_x * e for c, e in zip(cx, ext)]
    cy = [c + offset_y * e for c, e in zip(cy, ext)]
    cx, cy = smooth_series(cx, smooth), smooth_series(cy, smooth)
    ext = [math.exp(v) for v in smooth_series([math.log(e) for e in ext], 2.0 * smooth)]
    limit = min(width / ax, height / ay)
    if scale == SCALE_FIXED:
        sides = [min(limit, padding * max(ext))] * len(ext)
    else:
        sides = [min(limit, padding * e) for e in ext]
    path = []
    for x, y, s in zip(cx, cy, sides):
        hx, hy = 0.5 * s * ax, 0.5 * s * ay
        path.append((min(max(x, hx), width - hx), min(max(y, hy), height - hy), s) if inside else (x, y, s))
    return path


def plan_window(boxes, width: int, height: int, size: int, ratio: float, padding: float = 1.8, smooth: float = 6.0,
                scale: str = SCALE_FIXED, offset_x: float = 0.0, offset_y: float = 0.0, multiple: int = 32, inside: bool = True):
    """The path and the crop that goes with it: (path, (crop width, crop height), aspect).

    size is the crop's longest side; 0 means the window's own pixel size (moved up to the multiple). The crop's
    sides sit on the multiple, so its exact proportion is the one of those two numbers: the windows are planned
    with it, and a crop is never stretched.
    """
    aspect = aspect_factors(ratio)
    for _ in range(4):
        path = plan_path(boxes, width, height, padding, smooth, scale, offset_x, offset_y, aspect, inside)
        dims = crop_dims(size if size > 0 else native_size(path, multiple), ratio, multiple)
        exact = aspect_factors(dims[0] / float(dims[1]))
        if abs(exact[0] - aspect[0]) < 1e-9 and abs(exact[1] - aspect[1]) < 1e-9:
            break
        aspect = exact
    return path, dims, aspect


def limit_enlarge(path, crop_long: int, max_enlarge: float, width: int, height: int, aspect=SQUARE, inside: bool = True, fade: bool = True):
    """Hold the windows at the smallest size a limit of enlargement allows: (path, weights).

    A window of `side` pixels of the shot shown in a crop whose longest side is `crop_long` is enlarged crop_long / side times. With a
    limit no window goes below crop_long / max_enlarge: a subject smaller than that keeps more of its surroundings in the crop instead of
    being blown up, so the model is never asked to invent what the shot does not have.

    weights (None when nothing fades, or with fade off) say how much of each frame's refine is worth pasting: 1 while the subject needs up
    to the limit, falling to 0 where it would need twice the limit. There the zone is too small in the shot to be redrawn, and it is left
    as the shot has it. The weights follow the size the window asked for, which is already smooth in time.
    """
    if max_enlarge <= 0:
        return list(path), None
    floor = crop_long / float(max_enlarge)
    if inside:
        floor = min(floor, width / aspect[0], height / aspect[1])
    out, weights = [], []
    for cx, cy, side in path:
        need = crop_long / max(side, 1e-6)
        weights.append(min(1.0, max(0.0, 2.0 - need / float(max_enlarge))))
        if side < floor:
            side = floor
            if inside:
                hx, hy = 0.5 * side * aspect[0], 0.5 * side * aspect[1]
                cx, cy = min(max(cx, hx), width - hx), min(max(cy, hy), height - hy)
        out.append((cx, cy, side))
    return out, (weights if fade and min(weights) < 1.0 else None)


def describe_limit(asked, path, weights, crop_long: int, max_enlarge: float) -> str:
    """What the limit of enlargement did, for the node's info: `asked` is the path before the limit."""
    held = [i for i, (a, b) in enumerate(zip(asked, path)) if b[2] > a[2] + 1e-6]
    if not held:
        return "max_enlarge x%g: never reached (the crop enlarges up to x%.2f)" % (max_enlarge, crop_long / min(p[2] for p in path))
    lines = ["max_enlarge x%g: the window is held at %.0f px on %d frame(s) (%d to %d), where the zone asked for up to x%.1f"
             % (max_enlarge, path[held[0]][2], len(held), held[0], held[-1], crop_long / min(asked[i][2] for i in held))]
    if weights:
        gone = [i for i, w in enumerate(weights) if w <= 0.0]
        faded = [i for i, w in enumerate(weights) if 0.0 < w < 1.0]
        lines.append("H3 Stable Stitch fades the paste out on %d frame(s) and leaves %d as the shot has them%s: there the zone is too small to redraw"
                     % (len(faded), len(gone), (" (%d to %d)" % (gone[0], gone[-1])) if gone else ""))
    return "\n".join(lines)


def path_report(boxes, path) -> dict:
    """What the smoothing removed: the trembling of the raw boxes around the path, in source pixels."""
    found = [(b, p) for b, p in zip(boxes, path) if b is not None]
    if not found:
        return {"found": 0, "frames": len(path), "jitter": 0.0, "travel": 0.0, "side_min": 0.0, "side_max": 0.0}
    step = [math.hypot(0.5 * (b[0] + b[2]) - 0.5 * (a[0] + a[2]), 0.5 * (b[1] + b[3]) - 0.5 * (a[1] + a[3]))
            for (a, _), (b, _) in zip(found, found[1:])]
    smooth_step = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:])]
    travel = sum(smooth_step)
    return {"found": len(found), "frames": len(path),
            "jitter": max(0.0, (sum(step) - travel) / max(1, len(step))),
            "travel": travel, "side_min": min(p[2] for p in path), "side_max": max(p[2] for p in path)}


def native_size(path, multiple: int = 32) -> int:
    """The window's own size in source pixels, moved up to a multiple: the crop that adds no invented pixels."""
    side = max(p[2] for p in path)
    return max(multiple, int(math.ceil(side / multiple - 1e-6)) * multiple)


def describe_track(track: dict, report: dict) -> str:
    size, lo, hi = track["size"], max(report["side_min"], 1e-6), max(report["side_max"], 1e-6)
    cw, ch = track.get("crop", (size, size))
    steady = hi - lo < 0.5
    lines = ["%d frames, subject found on %d" % (report["frames"], report["found"]),
             "window: %s px of the shot -> %d x %d crop (%s)" % (("%.0f" % hi) if steady else ("%.0f to %.0f" % (lo, hi)), cw, ch,
                                                                ("x%.2f" % (size / hi)) if steady else ("x%.2f to x%.2f" % (size / hi, size / lo))),
             "trembling removed from the path: %.2f px per frame; path travel: %.0f px" % (report["jitter"], report["travel"])]
    if report["found"] < report["frames"]:
        lines.append("%d frame(s) without subject: the window is carried across them" % (report["frames"] - report["found"]))
    native = native_size(track["path"])
    if size > native:
        lines.append("the crop is enlarged with Lanczos: the detail comes from the refine, not from the enlargement (size 0 = native, %d px)" % native)
    elif size == native:
        lines.append("native size: the window's own pixels, nothing enlarged")
    over = [i for i, p in enumerate(track["path"]) if p[2] > 1.1 * size]
    if over:
        lines.append("on %d frame(s) (%d to %d) the window is larger than the crop, up to x%.2f: there the zone comes back with less detail "
                     "than the shot has. Raise size (0 = native), or keep the refine to the frames where the zone is smaller"
                     % (len(over), over[0], over[-1], hi / size))
    return "\n".join(lines)


# ───────────────────────────────────────────────────────────── masks to boxes
def _main_run(counts, speck: float):
    """(start, end) of the unbroken run of well-filled positions around the middle of the mask's weight.

    counts: how many mask pixels each column (or row) holds. Positions holding less than `speck` of the fullest
    one are treated as empty, so stray pixels and a second, separate blob do not stretch the box.
    """
    import torch

    floor = max(1.0, speck * float(counts.max()))
    valid = counts >= floor
    weight = counts * valid
    half = 0.5 * float(weight.sum())
    mid = int(torch.searchsorted(torch.cumsum(weight, 0), torch.tensor(half, dtype=weight.dtype, device=weight.device)))
    mid = min(mid, counts.numel() - 1)
    empty = torch.nonzero(~valid).flatten()
    left, right = empty[empty < mid], empty[empty > mid]
    return (int(left[-1]) + 1 if left.numel() else 0), (int(right[0]) if right.numel() else counts.numel())


def mask_boxes(mask, threshold: float = 0.5, speck: float = 0.02):
    """One (x0, y0, x1, y1) per frame of a MASK batch, in pixels with the far edges exclusive; None where it is empty.

    The box is the one of the mask's main body: loose pixels and separate smaller blobs are left out.
    """
    m = mask if mask.dim() == 3 else mask.reshape((-1,) + tuple(mask.shape[-2:]))
    on = (m > threshold).float()
    out = []
    for i in range(on.shape[0]):
        frame = on[i]
        if float(frame.sum()) == 0:
            out.append(None)
            continue
        x0, x1 = _main_run(frame.sum(dim=0), speck)
        y0, y1 = _main_run(frame[:, x0:x1].sum(dim=1), speck)
        x0b, x1b = _main_run(frame[y0:y1].sum(dim=0), speck)                  # again, now that the rows are known
        out.append((float(x0b), float(y0), float(x1b), float(y1)))
    return out


def complete_boxes(boxes, width: int, height: int, margin: float = 1.5, history: int = 16):
    """Rebuild the part of a subject that the frame's edge hides.

    A mask stops at the edge of the picture, so a subject that is leaving the frame gets a box that is too small
    and whose centre lags behind: a window placed from it lets the subject slide inside the crop. Here every box
    that touches an edge is extended beyond it: the hidden side comes from the subject's own proportions (the
    median width / height while it was whole) when the other dimension is still fully visible, and from the way
    its size was changing over the last frames when it is not. Boxes that touch no edge are returned as they are.
    Returns (boxes, how many were completed).
    """
    whole = [b for b in boxes if b is not None and b[0] > margin and b[1] > margin and b[2] < width - margin and b[3] < height - margin]
    if len(whole) < 3:
        return list(boxes), 0
    ratios = sorted((b[2] - b[0]) / max(1.0, b[3] - b[1]) for b in whole)
    ratio = ratios[len(ratios) // 2]

    def run(seq):
        out, sizes, done = [], [], 0                     # sizes: (frame, log height) of the boxes already known in full
        for i, b in enumerate(seq):
            if b is None:
                out.append(None)
                continue
            x0, y0, x1, y1 = b
            left, top, right, bottom = x0 <= margin, y0 <= margin, x1 >= width - margin, y1 >= height - margin
            if not (left or top or right or bottom):
                out.append(b)
                sizes.append((i, math.log(max(1.0, y1 - y0))))
                continue
            w, h = x1 - x0, y1 - y0
            free_w, free_h = not (left or right), not (top or bottom)
            if free_w and not free_h:
                h = max(h, w / ratio)
            elif free_h and not free_w:
                w = max(w, h * ratio)
            else:                                        # both dimensions are cut: follow the trend of the size
                recent = sizes[-history:]
                if len(recent) >= 2:
                    t0 = sum(t for t, _ in recent) / len(recent)
                    v0 = sum(v for _, v in recent) / len(recent)
                    den = sum((t - t0) ** 2 for t, _ in recent)
                    slope = sum((t - t0) * (v - v0) for t, v in recent) / den if den > 0 else 0.0
                    h = max(h, math.exp(v0 + slope * (i - t0)))
                elif recent:
                    h = max(h, math.exp(recent[-1][1]))
                h = max(h, w / ratio)
                w = max(w, h * ratio)
            # the visible edges stay where they are; the hidden ones move out. With both sides of a dimension hidden, grow evenly.
            if left and not right:
                x0 = x1 - w
            elif right and not left:
                x1 = x0 + w
            elif left and right:
                c = 0.5 * (x0 + x1); x0, x1 = c - 0.5 * w, c + 0.5 * w
            if top and not bottom:
                y0 = y1 - h
            elif bottom and not top:
                y1 = y0 + h
            elif top and bottom:
                c = 0.5 * (y0 + y1); y0, y1 = c - 0.5 * h, c + 0.5 * h
            out.append((x0, y0, x1, y1))
            sizes.append((i, math.log(max(1.0, y1 - y0))))
            done += 1
        return out, done

    forward, count = run(list(boxes))
    # a subject that ENTERS the frame is cut at the start of the clip: the same pass, backwards in time, completes those
    first_whole = next((i for i, b in enumerate(boxes) if b in whole), 0)
    if first_whole > 0:
        back, _ = run(list(boxes[:first_whole + 1])[::-1])
        forward[:first_whole + 1] = back[::-1]
    return forward, count


def _per_frame(items, n: int):
    """A list of exactly n entries: a single entry is repeated, a short one holds its last value."""
    items = list(items)
    if not items:
        raise ValueError("nothing to follow")
    return (items + [items[-1]] * n)[:n] if len(items) != 1 else items * n


# ───────────────────────────────────────────────────────────── warps
def _window_grid(path, out, width: int, height: int, device, dtype, aspect=SQUARE):
    """Sampling grid (B, out h, out w, 2) that reads each frame's window out of a (width x height) picture."""
    import torch

    ow, oh = _wh(out)
    tx = (torch.arange(ow, device=device, dtype=dtype) + 0.5) / ow           # pixel centres along the window, 0..1
    ty = (torch.arange(oh, device=device, dtype=dtype) + 0.5) / oh
    p = torch.tensor(path, device=device, dtype=dtype)
    ww, wh = p[:, 2:3] * aspect[0], p[:, 2:3] * aspect[1]
    xs = (p[:, 0:1] - 0.5 * ww) + tx[None, :] * ww                           # source x of every output column
    ys = (p[:, 1:2] - 0.5 * wh) + ty[None, :] * wh
    gx = (2.0 * xs / width - 1.0)[:, None, :].expand(-1, oh, -1)
    gy = (2.0 * ys / height - 1.0)[:, :, None].expand(-1, -1, ow)
    return torch.stack((gx, gy), dim=-1)


def _resize(x, size):
    import torch.nn.functional as F

    w, h = _wh(size)
    if x.shape[-1] == w and x.shape[-2] == h:
        return x
    down = w < x.shape[-1] or h < x.shape[-2]
    return F.interpolate(x, size=(h, w), mode="bicubic", align_corners=False, antialias=down)


def crop_frames(images, path, size, aspect=SQUARE):
    """Read every frame's window as a picture of `size` (a side, or (width, height)); IMAGE batch in and out.

    One Lanczos resampling straight from the frame's own pixels, at the window's sub-pixel place. Enlarging is plain
    interpolation: it invents nothing and keeps the texture a refine builds on, which a pixel upscale model flattens.
    Shrinking widens the kernel, so fine texture does not turn into shimmer. Where a window reaches beyond the frame
    the picture is mirrored at its edge: the model sees a plausible continuation instead of streaks, and nothing of
    it is pasted back (the mask is empty out there).
    """
    import torch

    n, h, w, _ = images.shape
    path = _per_frame(path, n)
    ow, oh = _wh(size)
    out = []
    for i in range(0, n, CHUNK):
        x = images[i:i + CHUNK].movedim(-1, 1).float()
        p = torch.tensor(path[i:i + CHUNK], device=x.device, dtype=torch.float64)
        ww, wh = p[:, 2] * aspect[0], p[:, 2] * aspect[1]
        tx = (torch.arange(ow, device=x.device, dtype=torch.float64) + 0.5) / ow          # pixel centres along the window, 0..1
        ty = (torch.arange(oh, device=x.device, dtype=torch.float64) + 0.5) / oh
        cx = (p[:, 0:1] - 0.5 * ww[:, None]) + tx[None, :] * ww[:, None] - 0.5             # source pixel of every output column
        cy = (p[:, 1:2] - 0.5 * wh[:, None]) + ty[None, :] * wh[:, None] - 0.5
        out.append(lanczos.read(x, cx, cy, ww / ow, wh / oh).clamp(0.0, 1.0).movedim(1, -1))
    return torch.cat(out, dim=0)


def crop_mask(mask, path, size, aspect=SQUARE):
    """The same windows read out of a MASK batch (B, H, W) -> (B, crop height, crop width). Outside the frame it is 0."""
    import torch
    import torch.nn.functional as F

    m = mask if mask.dim() == 3 else mask.reshape((-1,) + tuple(mask.shape[-2:]))
    n = max(m.shape[0], len(path))
    path = _per_frame(path, n)
    h, w = m.shape[-2:]
    out = []
    for i in range(0, n, CHUNK):
        part = path[i:i + CHUNK]
        x = m[[min(j, m.shape[0] - 1) for j in range(i, i + len(part))]].unsqueeze(1).float()      # a short mask batch holds its last frame
        grid = _window_grid(part, size, w, h, x.device, x.dtype, aspect)
        out.append(F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False).squeeze(1).clamp(0.0, 1.0))
    return torch.cat(out, dim=0)


def _blur(x, radius: float):
    """Gaussian blur of (B, 1, H, W), sigma = radius / 2, edges repeated."""
    import torch
    import torch.nn.functional as F

    if radius <= 0:
        return x
    sigma = max(0.5, radius / 2.0)
    r = max(1, int(math.ceil(2.5 * sigma)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))


def _grow(x, radius: int):
    """Grow (radius > 0) or shrink (radius < 0) a (B, 1, H, W) mask by that many pixels, with a round outline."""
    import torch
    import torch.nn.functional as F

    if radius == 0:
        return x
    sign = 1.0 if radius > 0 else -1.0
    x = x * sign
    for k in range(abs(int(radius))):
        if k % 2 == 0:          # a square step, then a plus-shaped one: together they draw an octagon, not a box
            x = F.max_pool2d(x, kernel_size=3, stride=1, padding=1)
        else:
            x = torch.maximum(F.max_pool2d(x, kernel_size=(1, 3), stride=1, padding=(0, 1)), F.max_pool2d(x, kernel_size=(3, 1), stride=1, padding=(1, 0)))
    return x * sign


def shape_mask(mask, expand: int = 0, feather: int = 0, time_smooth: int = 0):
    """Grow a MASK batch by `expand` pixels and fade it out over `feather` pixels beyond that edge.

    The feather goes outwards: what the (grown) mask covered stays solid, and the fall to zero happens outside
    it, so a paste keeps the whole subject and loses itself in its surroundings instead of cutting along the
    outline. A negative expand shrinks the mask first. time_smooth averages every frame with that many
    neighbours on each side. Wide shapes are worked at a reduced size: a soft mask has no detail to lose.
    """
    import torch
    import torch.nn.functional as F

    x = mask.unsqueeze(1).float()
    if time_smooth > 0 and x.shape[0] > 1:
        k = 2 * int(time_smooth) + 1
        seq = x.squeeze(1).movedim(0, -1).reshape(1, -1, x.shape[0])              # (1, H*W, T)
        seq = F.avg_pool1d(F.pad(seq, (time_smooth, time_smooth), mode="replicate"), kernel_size=k, stride=1)
        x = seq.reshape(x.shape[2], x.shape[3], x.shape[0]).movedim(-1, 0).unsqueeze(1)
    expand, feather = int(expand), max(0, int(feather))
    if expand == 0 and feather == 0:
        return x.squeeze(1).clamp(0.0, 1.0)
    step = max(1, min(8, (abs(expand) + feather) // 16))
    h, w = x.shape[-2:]
    out = []
    for i in range(0, x.shape[0], CHUNK):
        part = x[i:i + CHUNK]
        if step > 1:
            part = F.interpolate(part, size=(max(1, h // step), max(1, w // step)), mode="area")
        grown = _grow(part, int(round((expand + feather) / step)) if expand + feather >= 0 else int(round(expand / step)))
        if expand + feather < 0 and feather:
            grown = _grow(grown, int(round(feather / step)))
        if feather:
            grown = _blur(grown, feather / step)
        if step > 1:
            grown = F.interpolate(grown, size=(h, w), mode="bilinear", align_corners=False)
        out.append(grown)
    return torch.cat(out, dim=0).squeeze(1).clamp(0.0, 1.0)


def edge_fade(size, border: int, device=None, dtype=None):
    """A (height, width) weight that is 1 inside and falls to 0 over `border` pixels at the four edges of the crop."""
    import torch

    w, h = _wh(size)
    if border <= 0:
        return torch.ones((h, w), device=device, dtype=dtype or torch.float32)

    def ramp(n):
        t = (torch.arange(n, device=device, dtype=dtype or torch.float32) + 0.5)
        r = (torch.minimum(t, n - t) / float(border)).clamp(0.0, 1.0)
        return r * r * (3.0 - 2.0 * r)

    return ramp(h)[:, None] * ramp(w)[None, :]


def stitch_frames(images, crop, path, mask=None, border: int = 0, aspect=None):
    """Paste every processed crop back through its own window (the inverse of crop_frames).

    images: the original frames (B, H, W, C). crop: the processed crops (B, h, w, C), any size of the window's shape.
    mask:   what to paste, in crop space (B or 1, h, w), already shaped; None pastes the whole window.
    aspect: the window's shape; read from the crop's own proportions when it is not given.
    border: fade the paste out over this many crop pixels at the window's edge, so the edge never shows.
    Returns (frames, alpha) with alpha (B, H, W) in the shot's own space.
    """
    import torch
    import torch.nn.functional as F

    n, h, w, c = images.shape
    if crop.shape[0] != n:
        raise ValueError("the crop has %d frames and the original %d: they must be the same clip" % (crop.shape[0], n))
    path = _per_frame(path, n)
    ch, cw = int(crop.shape[1]), int(crop.shape[2])
    ax, ay = aspect if aspect is not None else aspect_factors(cw / float(ch))
    out = images.clone().float()
    alpha_all = torch.zeros((n, h, w), dtype=torch.float32, device=images.device)
    fade = edge_fade((cw, ch), border, images.device)
    for i in range(n):
        cx, cy, side = path[i]
        ww, wh = side * ax, side * ay
        x0, y0 = int(math.floor(cx - 0.5 * ww)), int(math.floor(cy - 0.5 * wh))
        x1, y1 = int(math.ceil(cx + 0.5 * ww)), int(math.ceil(cy + 0.5 * wh))
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            continue
        layer = crop[i:i + 1, ..., :c].movedim(-1, 1).float()
        a = fade[None, None] if mask is None else (mask[min(i, mask.shape[0] - 1)][None, None].float())
        if mask is not None:
            if a.shape[-1] != cw or a.shape[-2] != ch:
                a = F.interpolate(a, size=(ch, cw), mode="bilinear", align_corners=False)
            a = a * fade[None, None]
        native = (max(1, int(round(ww))), max(1, int(round(wh))))
        both = _resize(torch.cat((layer, a), dim=1), native)                       # to the window's own scale, antialiased
        # where every pixel of the destination region falls inside the window, in the window's -1..1 coordinates
        u = (torch.arange(x0, x1, device=images.device, dtype=torch.float32) + 0.5 - (cx - 0.5 * ww)) / ww
        v = (torch.arange(y0, y1, device=images.device, dtype=torch.float32) + 0.5 - (cy - 0.5 * wh)) / wh
        grid = torch.stack(((2.0 * u - 1.0)[None, :].expand(v.shape[0], -1), (2.0 * v - 1.0)[:, None].expand(-1, u.shape[0])), dim=-1)[None]
        warped = F.grid_sample(both, grid, mode="bicubic", padding_mode="border", align_corners=False)
        inside = ((u >= 0) & (u <= 1))[None, :] & ((v >= 0) & (v <= 1))[:, None]
        al = (warped[0, c] * inside).clamp(0.0, 1.0)
        region = out[i, y0:y1, x0:x1, :]
        out[i, y0:y1, x0:x1, :] = region * (1.0 - al[..., None]) + warped[0, :c].movedim(0, -1).clamp(0.0, 1.0) * al[..., None]
        alpha_all[i, y0:y1, x0:x1] = al
    return out, alpha_all


# ───────────────────────────────────────────────────────────── locking onto the subject's own pixels
def residual_shifts(crop, mask, max_shift: float = 0.15, refine: int = 5):
    """How far the subject moves inside the crop from each frame to the next, read from its pixels.

    crop: (B, S, S, C) pictures; mask: (B, S, S) where the subject is. Returns B-1 (dx, dy) pairs as fractions of
    the crop's side. Two stages: the whole-pixel move comes from correlating the pictures' edges under the mask
    (so a move of many pixels is found), then a few least-squares steps on the pixels themselves settle the
    fraction of a pixel. Moves larger than max_shift of the side are not looked for.
    """
    import torch
    import torch.nn.functional as F

    n, size = crop.shape[0], crop.shape[1]
    if n < 2:
        return []
    luma = _blur(crop[..., :3].float().mean(dim=-1).unsqueeze(1), 1.5).squeeze(1)
    soft = _blur(mask.unsqueeze(1).float(), max(2.0, size / 24.0)).squeeze(1)
    first, second, w = luma[:-1], luma[1:], soft[:-1]
    # stage 1: correlation of the edges, whitened enough to give a sharp peak without amplifying empty frequencies
    gy, gx = torch.gradient(luma, dim=(1, 2))
    cross = (torch.fft.fft2(gx[:-1] * w) * torch.conj(torch.fft.fft2(gx[1:] * w)) + torch.fft.fft2(gy[:-1] * w) * torch.conj(torch.fft.fft2(gy[1:] * w)))
    mag = cross.abs()
    cross = cross / (mag + 0.1 * mag.mean(dim=(-2, -1), keepdim=True) + 1e-12)
    surface = torch.fft.fftshift(torch.fft.ifft2(cross).real, dim=(-2, -1))
    reach = max(2, int(round(max_shift * size)))
    centre = size // 2
    near = surface[:, centre - reach:centre + reach + 1, centre - reach:centre + reach + 1]
    peak = near.flatten(1).argmax(dim=1)
    span = near.shape[-1]
    # the peak marks where the first frame has to go to meet the second, mirrored by fftshift: the subject moved the other way
    d = torch.stack((-((peak % span).float() - reach), -(torch.div(peak, span, rounding_mode="floor").float() - reach)), dim=1)
    # stage 2: least squares on the pixels under the mask
    t = (torch.arange(size, device=crop.device, dtype=torch.float32) + 0.5) / size * 2.0 - 1.0
    base = torch.stack((t[None, :].expand(size, -1), t[:, None].expand(-1, size)), dim=-1)
    for _ in range(refine):
        grid = base[None] + (2.0 * d / size)[:, None, None, :]
        moved = F.grid_sample(second.unsqueeze(1), grid, mode="bilinear", padding_mode="border", align_corners=False).squeeze(1)
        my, mx = torch.gradient(moved, dim=(1, 2))
        err = moved - first
        sxx, sxy, syy = (w * mx * mx).sum(dim=(1, 2)), (w * mx * my).sum(dim=(1, 2)), (w * my * my).sum(dim=(1, 2))
        bx, by = (w * mx * err).sum(dim=(1, 2)), (w * my * err).sum(dim=(1, 2))
        det = sxx * syy - sxy * sxy
        ok = det > 1e-12
        det = torch.where(ok, det, torch.ones_like(det))
        step = torch.stack((-(syy * bx - sxy * by) / det, -(sxx * by - sxy * bx) / det), dim=1).clamp(-2.0, 2.0)
        d = d + torch.where(ok[:, None], step, torch.zeros_like(step))
    empty = w.sum(dim=(1, 2)) < 4.0
    d = torch.where(empty[:, None], torch.zeros_like(d), d).clamp(-float(reach), float(reach))
    return [(float(x) / size, float(y) / size) for x, y in d]


def lock_path(images, mask, path, sigma: float, work: int = 192, rounds: int = 2, aspect=SQUARE, inside: bool = True):
    """Move the windows with the subject's own fast motion, so that it holds still inside the crop.

    The mask says where the subject is, but its outline trembles and a smoothed path cannot follow a step or a
    nod. Here the subject's motion inside the crop is measured on its pixels and the part of it that is faster
    than the smoothing (`sigma`, in frames) is added to the path: the slow travel still comes from the mask,
    the quick motion from the picture. The windows keep their size and stay inside the frame. The motion is
    measured on a square of the window's side, whatever the window's own shape.
    """
    if sigma <= 0 or len(path) < 3:
        return list(path)
    h, w = images.shape[1:3]
    path = list(path)
    for _ in range(rounds):
        small = crop_frames(images, path, work)
        small_mask = crop_mask(mask, path, work)
        steps = residual_shifts(small, small_mask)
        px, py, ax, ay = [0.0], [0.0], 0.0, 0.0
        for (dx, dy), p in zip(steps, path):
            ax += dx * p[2]
            ay += dy * p[2]
            px.append(ax)
            py.append(ay)
        sx, sy = smooth_series(px, sigma), smooth_series(py, sigma)
        moved = []
        for (cx, cy, side), x, y, lx, ly in zip(path, px, py, sx, sy):
            hx, hy = 0.5 * side * aspect[0], 0.5 * side * aspect[1]
            nx, ny = cx + x - lx, cy + y - ly
            moved.append((min(max(nx, hx), w - hx), min(max(ny, hy), h - hy), side) if inside else (nx, ny, side))
        path = moved
    return path


def window_mask(path, width: int, height: int, aspect=SQUARE):
    """The window of every frame drawn in the shot's own space, (B, H, W): the context window, to look at or to reuse."""
    import torch

    xs = torch.arange(width, dtype=torch.float32) + 0.5
    ys = torch.arange(height, dtype=torch.float32) + 0.5
    out = torch.zeros((len(path), height, width), dtype=torch.float32)
    for i, (cx, cy, side) in enumerate(path):
        out[i] = ((ys - cy).abs() <= 0.5 * side * aspect[1])[:, None].float() * ((xs - cx).abs() <= 0.5 * side * aspect[0])[None, :].float()
    return out


def make_track(path, width: int, height: int, size, mask=None, aspect=None, weight=None) -> dict:
    """What H3 Stable Stitch needs to undo the crop: the frame size, the crop size, the window's shape and the window of every frame.
    `weight`, when given, is how much of each frame's refine to paste (the fade of a limit of enlargement)."""
    cw, ch = _wh(size)
    return {"width": int(width), "height": int(height), "size": max(cw, ch), "crop": (cw, ch),
            "aspect": tuple(aspect) if aspect is not None else aspect_factors(cw / float(ch)),
            "path": [tuple(float(v) for v in p) for p in path], "mask": mask,
            "weight": [float(w) for w in weight] if weight else None}


# ───────────────────────────────────────────────────────────── the anchor frame
ANCHOR_LARGEST, ANCHOR_LAST, ANCHOR_FIRST, ANCHOR_INDEX = "largest (most pixels of its own)", "last frame", "first frame", "frame index"
ANCHOR_PICKS = (ANCHOR_LARGEST, ANCHOR_LAST, ANCHOR_FIRST, ANCHOR_INDEX)
ANCHOR_ENDS = 0.97


def window_pixels(path, width: int, height: int, aspect=SQUARE):
    """Pixels of the shot inside each frame's window: its area, without the part that falls outside the picture."""
    out = []
    for cx, cy, side in path:
        hx, hy = 0.5 * side * aspect[0], 0.5 * side * aspect[1]
        out.append(max(0.0, min(float(width), cx + hx) - max(0.0, cx - hx)) * max(0.0, min(float(height), cy + hy) - max(0.0, cy - hy)))
    return out


def anchor_scores(path, width: int, height: int, aspect=SQUARE, coverage=None):
    """Pixels of the shot that belong to the subject, frame by frame: what its window holds, times the part of the crop the subject fills
    (`coverage`, one number per frame, when a mask is at hand). The frame with the most is the one worth re-rendering as a still."""
    pixels = window_pixels(path, width, height, aspect)
    if coverage is None:
        return pixels
    cover = _per_frame([max(0.0, float(c)) for c in coverage], len(pixels))
    return [p * c for p, c in zip(pixels, cover)]


def pick_anchor(scores, pick: str = ANCHOR_LARGEST, index: int = 0) -> int:
    """Index of the frame to anchor. 'largest' takes the last frame, or else the first, when it is within 3 % of the best: an end frame
    rides as the last or first keyframe of the model, the route that needs nothing else."""
    n = len(scores)
    if n == 0:
        raise ValueError("no frames to pick an anchor from")
    if pick == ANCHOR_FIRST:
        return 0
    if pick == ANCHOR_LAST:
        return n - 1
    if pick == ANCHOR_INDEX:
        i = int(index) if index >= 0 else n + int(index)
        if not 0 <= i < n:
            raise ValueError("frame %d is outside the clip's %d frames" % (index, n))
        return i
    best = max(scores)
    if scores[-1] >= ANCHOR_ENDS * best:
        return n - 1
    if scores[0] >= ANCHOR_ENDS * best:
        return 0
    return max(range(n), key=lambda i: scores[i])


def describe_anchor(i: int, scores) -> str:
    n, low = len(scores), max(min(scores), 1e-6)
    lines = ["anchor: frame %d of %d (frame_idx %d), with %.1fx the subject pixels of the smallest frame" % (i + 1, n, i, scores[i] / low)]
    if i == n - 1:
        lines.append("it is the last frame: connect the re-rendered still as last_frame (first frame + last frame model)")
    elif i == 0:
        lines.append("it is the first frame: connect the re-rendered still as first_frame")
    else:
        lines.append("it is inside the clip: cut the clip at that frame and refine each half towards it (the still as last frame of the first "
                     "half and first frame of the second). 'Add Guide for MiniMax H3' (frame_idx %d) holds that frame alone, and only on a "
                     "guide position (a multiple of 17)" % i)
    return "\n".join(lines)


def reverse_audio(audio):
    """A ComfyUI AUDIO played backwards (None stays None)."""
    if audio is None:
        return None
    out = dict(audio)
    out["waveform"] = audio["waveform"].flip(-1)
    return out


def track_aspect(track: dict):
    """The window's shape stored in a track (a square for tracks made before shapes existed)."""
    return tuple(track.get("aspect") or SQUARE)


def path_for(track: dict, width: int, height: int):
    """The track's windows in a picture of another size with the same proportions (the shot enlarged after the crop)."""
    sx, sy = width / track["width"], height / track["height"]
    if abs(sx - sy) > 0.01 * max(sx, sy):
        raise ValueError("the frames are %dx%d and the crop was taken from %dx%d: different proportions, the windows cannot be carried over"
                         % (width, height, track["width"], track["height"]))
    if abs(sx - 1.0) < 1e-6:
        return list(track["path"])
    return [(cx * sx, cy * sy, side * sx) for cx, cy, side in track["path"]]
