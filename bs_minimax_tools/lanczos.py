# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Lanczos resampling for the whole pack: every picture that is enlarged or reduced before the model sees it goes
through here.

Whatever is enlarged before an inference is enlarged with Lanczos, never with an upscale model: plain interpolation
invents nothing and leaves a clean, soft base for the model to draw on, where a pixel upscale model flattens surfaces
and breaks the texture the inference builds on.

torch is imported inside the functions, so the module loads without it. Pictures are (B, C, H, W).
"""
from __future__ import annotations

import math

LOBES = 3


def kernel(t, lobes: int = LOBES):
    """The Lanczos kernel: sinc(t) * sinc(t / lobes) inside its lobes, 0 outside."""
    import torch

    t = t.abs()
    return torch.where(t < lobes, torch.sinc(t) * torch.sinc(t / lobes), torch.zeros_like(t))


def taps(centres, step, length: int, lobes: int = LOBES):
    """The source pixels every output pixel reads along one axis, and their weights: (B, out, K) each.

    centres: (B, out), where every output pixel sits in the source, in pixels (0 = the centre of the first one).
    step: (B,), source pixels per output pixel. Above 1 the read shrinks the picture and the kernel widens by as much:
    that is the antialiasing. Pixels beyond the picture's edge are mirrored back in. The weights of an output pixel sum
    to 1, and a read at the picture's own scale on whole pixels returns those pixels.
    """
    import torch

    s = step.clamp(min=1.0)[:, None, None]
    reach = int(math.ceil(lobes * float(s.max())))
    index = (torch.floor(centres).long() - reach + 1)[:, :, None] + torch.arange(2 * reach, device=centres.device)
    weights = kernel((index.to(centres.dtype) - centres[:, :, None]) / s, lobes)
    weights = weights / weights.sum(dim=-1, keepdim=True)
    turn = torch.remainder(index, 2 * length)
    return torch.where(turn < length, turn, 2 * length - 1 - turn), weights         # mirrored at the picture's edges


def _along(x, index, weights, rows: bool):
    """One axis of the read: the weighted sum of the K source pixels of every output pixel."""
    out = None
    b, c, h, w = x.shape
    for k in range(index.shape[-1]):
        if rows:                                                                # along the height
            term = x.gather(2, index[:, None, :, None, k].expand(b, c, -1, w)) * weights[:, None, :, None, k]
        else:                                                                   # along the width
            term = x.gather(3, index[:, None, None, :, k].expand(b, c, h, -1)) * weights[:, None, None, :, k]
        out = term if out is None else out + term
    return out


def read(x, cx, cy, step_x, step_y):
    """Pictures (B, C, H, W) read at the source places cx (B, out w) and cy (B, out h): (B, C, out h, out w).

    Each picture has its own places, so a window that moves and changes size from frame to frame is read in one
    resampling, straight from the picture's own pixels. Not clamped: Lanczos overshoots a little at hard edges.
    """
    ix, wx = taps(cx, step_x, x.shape[-1])
    iy, wy = taps(cy, step_y, x.shape[-2])
    first, last = int(iy.min()), int(iy.max())                                  # only the rows the read needs
    part = _along(x[:, :, first:last + 1], ix, wx.to(x.dtype), rows=False)
    return _along(part, iy - first, wy.to(x.dtype), rows=True)


def resize(x, width: int, height: int):
    """Pictures (B, C, H, W) brought to width x height with Lanczos; the kernel widens when the picture shrinks."""
    import torch

    if x.shape[-1] == width and x.shape[-2] == height:
        return x
    b = x.shape[0]
    sx, sy = x.shape[-1] / float(width), x.shape[-2] / float(height)
    cx = ((torch.arange(width, device=x.device, dtype=torch.float64) + 0.5) * sx - 0.5)[None].expand(b, -1)
    cy = ((torch.arange(height, device=x.device, dtype=torch.float64) + 0.5) * sy - 0.5)[None].expand(b, -1)
    one = torch.ones((b,), device=x.device, dtype=torch.float64)
    return read(x.float(), cx, cy, one * sx, one * sy)
