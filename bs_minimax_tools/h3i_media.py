# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Tensor work for the still-image nodes: resize, crop a region and paste it back, cut a sheet into
panels, prepare an inpaint mask. Images are ComfyUI IMAGE tensors [B, H, W, C] in 0..1, masks [B, H, W].

torch is imported inside the functions so the pure modules and their tests do not need it.
"""
from __future__ import annotations

from . import h3i_grid as IG
from .h3_media import _resize_frames

FITS = ("crop (fill)", "pad (letterbox)", "stretch")


def image_size(images) -> tuple:
    """(width, height) of an IMAGE tensor."""
    return int(images.shape[2]), int(images.shape[1])


def resize(images, width: int, height: int, fit: str = "crop (fill)"):
    if fit not in FITS:
        raise ValueError("unknown fit %r, use one of: %s" % (fit, ", ".join(FITS)))
    return _resize_frames(images, int(width), int(height), fit)


def prepare(images, megapixel_target: float = 16.0, aspect=None, fit: str = "crop (fill)", allow_upscale: bool = True):
    """The picture to edit, brought to a megapixel target on the 32 px grid.

    aspect None keeps the picture's own shape (only a few pixels are cropped to reach the grid);
    otherwise the picture is cropped or padded to that ratio.
    """
    w, h = image_size(images)
    if aspect:
        aw, ah = IG.parse_aspect(IG.ASPECTS.get(aspect, aspect) if isinstance(aspect, str) else aspect)
        base_w, base_h = (w, int(round(w * ah / aw))) if w / h < aw / ah else (int(round(h * aw / ah)), h)
        if fit == "pad (letterbox)":
            base_w, base_h = (int(round(h * aw / ah)), h) if w / h < aw / ah else (w, int(round(w * ah / aw)))
    else:
        base_w, base_h = w, h
    tw, th = IG.fit_to_megapixels(base_w, base_h, megapixel_target, IG.MULTIPLE, allow_upscale)
    return resize(images, tw, th, fit if aspect else "crop (fill)")


def lighten_reference(images):
    """Shrink a reference so H3-Image encodes it at its minimum size (1024 px short edge)."""
    w, h = image_size(images)
    tw, th = IG.light_reference_size(w, h)
    return images if (tw, th) == (w, h) else resize(images, tw, th, "stretch")


# ───────────────────────────────────────────────────────────── regions
def mask_bbox(mask, threshold: float = 0.5):
    """(x, y, w, h) of everything above the threshold in a MASK, over the whole batch; None when empty."""
    import torch

    m = mask
    if m.dim() == 2:
        m = m.unsqueeze(0)
    on = (m > threshold).any(dim=0)
    if not bool(on.any()):
        return None
    ys = torch.where(on.any(dim=1))[0]
    xs = torch.where(on.any(dim=0))[0]
    x0, x1, y0, y1 = int(xs[0]), int(xs[-1]) + 1, int(ys[0]), int(ys[-1]) + 1
    return x0, y0, x1 - x0, y1 - y0


def crop_region(images, region: IG.Region, work: bool = True):
    """The region of the picture; with work=True resized to the region's working size."""
    crop = images[:, region.y:region.y + region.h, region.x:region.x + region.w, :]
    if work and region.work_w and (region.work_w, region.work_h) != (region.w, region.h):
        crop = resize(crop, region.work_w, region.work_h, "stretch")
    return crop


def crop_mask(mask, region: IG.Region, work: bool = True):
    import torch.nn.functional as F

    m = mask if mask.dim() == 3 else mask.unsqueeze(0)
    m = m[:, region.y:region.y + region.h, region.x:region.x + region.w]
    if work and region.work_w and (region.work_w, region.work_h) != (region.w, region.h):
        m = F.interpolate(m.unsqueeze(1).float(), size=(region.work_h, region.work_w), mode="bilinear", align_corners=False).squeeze(1)
    return m.clamp(0.0, 1.0)


def feather_alpha(height: int, width: int, feather: int, open_edges=(True, True, True, True)):
    """A [H, W] ramp from 0 at the rectangle's edges to 1 after `feather` pixels.

    open_edges = (left, top, right, bottom): False for a side that lies on the picture's border, which
    is then not feathered (there is nothing outside to blend with).
    """
    import torch

    alpha = torch.ones((height, width), dtype=torch.float32)
    f = int(max(0, min(feather, (min(height, width) - 1) // 2)))
    if f == 0:
        return alpha
    ramp = (torch.arange(f, dtype=torch.float32) + 0.5) / f
    left, top, right, bottom = open_edges
    if left:
        alpha[:, :f] *= ramp.view(1, f)
    if right:
        alpha[:, width - f:] *= ramp.flip(0).view(1, f)
    if top:
        alpha[:f, :] *= ramp.view(f, 1)
    if bottom:
        alpha[height - f:, :] *= ramp.flip(0).view(f, 1)
    return alpha


def _box_blur(mask2d, radius: int):
    import torch.nn.functional as F

    if radius <= 0:
        return mask2d
    k = 2 * int(radius) + 1
    x = mask2d.view(1, 1, *mask2d.shape)
    x = F.pad(x, (radius, radius, radius, radius), mode="replicate")
    x = F.avg_pool2d(x, kernel_size=k, stride=1)
    return x.view(*mask2d.shape)


def paste_region(images, crop, region: IG.Region, feather: int = 32, mask=None):
    """Put an edited crop back into the picture it was cut from.

    The crop is resized to the region's own pixels and blended with a feathered edge, so the rest of the
    picture is never resampled. With a MASK only the masked part is replaced, with the mask softened by
    the same feather. The mask may be the picture's (it is cut to the region) or the crop's own, at the
    size the crop was worked at (it is scaled to the region).
    """
    import torch

    if image_size(images) != (region.image_w, region.image_h):
        raise ValueError("the picture is %dx%d but the region was cut from %dx%d" % (image_size(images) + (region.image_w, region.image_h)))
    if crop.shape[0] not in (1, images.shape[0]):
        raise ValueError("the crop batch (%d) does not match the picture batch (%d)" % (crop.shape[0], images.shape[0]))
    patch = crop[..., :images.shape[-1]]
    if image_size(patch) != (region.w, region.h):
        patch = resize(patch, region.w, region.h, "stretch")
    open_edges = (region.x > 0, region.y > 0, region.x + region.w < region.image_w, region.y + region.h < region.image_h)
    if mask is not None:
        m3 = mask if mask.dim() == 3 else mask.unsqueeze(0)
        if (m3.shape[-1], m3.shape[-2]) == (region.image_w, region.image_h):
            m = crop_mask(m3, region, work=False)[0].float()
        elif abs(m3.shape[-1] * region.h - m3.shape[-2] * region.w) <= 2 * max(m3.shape[-1], m3.shape[-2]):       # the crop's own mask
            import torch.nn.functional as F
            m = F.interpolate(m3[:1].unsqueeze(1).float(), size=(region.h, region.w), mode="bilinear", align_corners=False)[0, 0].clamp(0.0, 1.0)
        else:
            raise ValueError("the mask is %dx%d: it has to be the picture's (%dx%d) or the crop's (same shape as the %dx%d region)"
                             % (m3.shape[-1], m3.shape[-2], region.image_w, region.image_h, region.w, region.h))
        alpha = _box_blur(m, max(0, int(feather) // 2)).clamp(0.0, 1.0)
        alpha = alpha * feather_alpha(region.h, region.w, min(int(feather), 8), open_edges)
    else:
        alpha = feather_alpha(region.h, region.w, int(feather), open_edges)
    alpha = alpha.to(images.device, images.dtype).view(1, region.h, region.w, 1)
    out = images.clone()
    target = out[:, region.y:region.y + region.h, region.x:region.x + region.w, :]
    out[:, region.y:region.y + region.h, region.x:region.x + region.w, :] = target * (1.0 - alpha) + patch.to(images.device, images.dtype) * alpha
    return out.clamp(0.0, 1.0)


def _local_contrast(images, size):
    """[B, H, W, C] -> [1, 1, h, w]: grey, reduced, with the local mean taken out and the local contrast evened,
    so a change of exposure or colour in the edit does not count as a difference."""
    import torch.nn.functional as F

    g = images[:1, ..., :3].float().mean(dim=-1).unsqueeze(1)
    g = F.interpolate(g, size=size, mode="area")
    k = max(3, (min(size) // 24) | 1)
    mean = F.avg_pool2d(F.pad(g, (k // 2,) * 4, mode="reflect"), k, 1)
    d = g - mean
    std = F.avg_pool2d(F.pad(d * d, (k // 2,) * 4, mode="reflect"), k, 1).sqrt()
    return d / (std + 0.02)


def _scale_shift_warp(x, sx: float, sy: float, tx: float, ty: float, mode: str = "bilinear"):
    """Sample [B, C, H, W] at (sx * u + tx, sy * v + ty), u and v running from -1 to 1 across the picture."""
    import torch
    import torch.nn.functional as F

    b, c, h, w = x.shape
    theta = torch.tensor([[[sx, 0.0, tx], [0.0, sy, ty]]], dtype=x.dtype, device=x.device).repeat(b, 1, 1)
    grid = F.affine_grid(theta, (b, c, h, w), align_corners=False)
    return F.grid_sample(x, grid, mode=mode, padding_mode="border", align_corners=False), grid


def estimate_scale_shift(moved, reference, base: int = 1024, levels: int = 4, iterations: int = 25):
    """Scale on each axis and shift that lay `moved` over `reference` (same size, [B, H, W, C]).

    reference(u, v) ~ moved(sx * u + tx, sy * v + ty) in coordinates from -1 to 1. Coarse to fine, by least squares
    on the pictures' local contrast, with weights that fade where the two differ (the parts the edit changed).
    Returns ((sx, sy, tx, ty), share of the picture where both agree after it, mean difference before, mean difference after).
    """
    import torch
    import torch.nn.functional as F

    h, w = int(reference.shape[1]), int(reference.shape[2])
    p = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float64)
    share = before = after = 0.0
    for level in range(levels - 1, -1, -1):
        f = base / max(h, w) / (2 ** level)
        size = (max(16, min(h, round(h * f))), max(16, min(w, round(w * f))))
        a = _local_contrast(reference, size).cpu()
        b = _local_contrast(moved, size).cpu()
        hh, ww = size
        v, u = torch.meshgrid(torch.linspace(-1 + 1 / hh, 1 - 1 / hh, hh), torch.linspace(-1 + 1 / ww, 1 - 1 / ww, ww), indexing="ij")
        inner = ((u.abs() < 0.96) & (v.abs() < 0.96)).double().reshape(-1)
        r = sigma = None
        for _ in range(iterations):
            bw, _grid = _scale_shift_warp(b, float(p[0]), float(p[1]), float(p[2]), float(p[3]))
            px = F.pad(bw, (1, 1, 0, 0), mode="replicate")
            py = F.pad(bw, (0, 0, 1, 1), mode="replicate")
            gu = (px[..., 2:] - px[..., :-2])[0, 0] * (ww / 4.0)
            gv = (py[..., 2:, :] - py[..., :-2, :])[0, 0] * (hh / 4.0)
            r = (bw - a)[0, 0].double().reshape(-1)
            jac = torch.stack([(gu * u).reshape(-1), (gv * v).reshape(-1), gu.reshape(-1), gv.reshape(-1)], dim=1).double()
            sigma = 1.4826 * r.abs().median().clamp(min=0.05)
            weight = inner / (1.0 + (r / (2.0 * sigma)) ** 2)
            jw = jac * weight.unsqueeze(1)
            step = torch.linalg.solve(jw.T @ jac + 1e-6 * torch.eye(4, dtype=torch.float64), -(jw.T @ r))
            p = p + step
            if float(step.abs().max()) < 2e-5:
                break
        area = inner.sum().clamp(min=1.0)
        share = float(((r.abs() < 2.0 * sigma).double() * inner).sum() / area)
        if level == 0:
            bw, _grid = _scale_shift_warp(b, float(p[0]), float(p[1]), float(p[2]), float(p[3]))
            before = float(((b - a)[0, 0].double().reshape(-1).abs() * inner).sum() / area)
            after = float(((bw - a)[0, 0].double().reshape(-1).abs() * inner).sum() / area)
    return tuple(float(x) for x in p), share, before, after


def register_crop(moved, reference, max_change: float = 0.05):
    """Lay an edited crop back over the crop it was made from, before pasting it.

    An edit often comes back a little larger or smaller and a few pixels off. Pasted like that, every line that
    crosses the edge of the zone breaks or doubles. This finds the scale (per axis) and the shift between the two
    and resamples the edited crop so that what the edit did not change lies where it was. Where the resampled
    crop has no pixels of its own (a thin band at an edge) the reference shows.

    Returns (crop, info). info: scale_x, scale_y (size of the edit against the reference), shift_x, shift_y (how far
    its centre moved, in pixels of the crop), agree (share of the picture where both match afterwards), gain (how
    many times smaller the difference between the two became) and applied. The crop is returned as it came when the
    change is larger than `max_change` (as a fraction of the size: a different picture, not a drift) or when laying
    it over the reference gains nothing (it was in place already), so a crop that needs no correction is not resampled.
    """
    import torch
    import torch.nn.functional as F

    if moved.shape[0] != 1 and reference.shape[0] not in (1, moved.shape[0]):
        raise ValueError("the reference batch (%d) does not match the crop batch (%d)" % (reference.shape[0], moved.shape[0]))
    h, w = int(moved.shape[1]), int(moved.shape[2])
    ref = reference[..., :3].to(moved.device)
    if image_size(ref) != (w, h):
        ref = F.interpolate(ref.movedim(-1, 1).float(), size=(h, w), mode="bilinear", align_corners=False, antialias=True).movedim(1, -1)
    (sx, sy, tx, ty), share, before, after = estimate_scale_shift(moved, ref)
    info = {"scale_x": sx, "scale_y": sy, "shift_x": tx * w / 2.0, "shift_y": ty * h / 2.0, "agree": share,
            "gain": before / max(after, 1e-9), "applied": True, "why": ""}
    limit = float(max_change)
    if abs(sx - 1.0) > limit or abs(sy - 1.0) > limit or abs(tx) > 2.0 * limit or abs(ty) > 2.0 * limit:
        info.update(applied=False, why="beyond max_change")
    elif after > 0.97 * before:
        info.update(applied=False, why="already in place")
    if not info["applied"]:
        return moved, info
    x = moved[..., :3].movedim(-1, 1).float()
    out, grid = _scale_shift_warp(x, sx, sy, tx, ty, mode="bicubic")
    cover = ((grid[..., 0].abs() <= 1.0) & (grid[..., 1].abs() <= 1.0)).unsqueeze(1).to(out.dtype)
    out = out.clamp(0.0, 1.0) * cover + ref.movedim(-1, 1).to(out.dtype) * (1.0 - cover)
    return out.movedim(1, -1).to(moved.dtype), info


def split_grid(images, rows: int, cols: int, trim: float = 0.0):
    """Cut a sheet into its panels, left to right and top to bottom, as one batch."""
    import torch

    cells = IG.grid_cells(image_size(images), rows, cols, trim)
    return torch.cat([images[:1, y:y + h, x:x + w, :] for x, y, w, h in cells], dim=0)


# ───────────────────────────────────────────────────────────── masks and conditioning
def inpaint_mask(mask, grow: int = 16, feather: int = 16, snap: int = IG.LATENT_DOWNSCALE):
    """A mask ready for Set Latent Noise Mask on H3-Image: grown, snapped outwards to the latent grid
    (one cell per 16 px) and feathered. Returns (mask for the latent, soft mask to composite the pixels)."""
    import torch
    import torch.nn.functional as F

    m = (mask if mask.dim() == 3 else mask.unsqueeze(0)).float().clamp(0.0, 1.0)
    x = m.unsqueeze(1)
    if grow > 0:
        x = F.max_pool2d(x, kernel_size=2 * int(grow) + 1, stride=1, padding=int(grow))
    hard = x
    if snap and snap > 1:
        h, w = x.shape[-2:]
        ph, pw = (-h) % snap, (-w) % snap
        cells = F.max_pool2d(F.pad(x, (0, pw, 0, ph)), kernel_size=snap, stride=snap)
        hard = F.interpolate(cells, scale_factor=snap, mode="nearest")[..., :h, :w]
    hard = (hard > 0.5).float()
    soft = hard
    if feather > 0:
        r = max(1, int(feather) // 2)
        k = 2 * r + 1
        soft = F.avg_pool2d(F.pad(hard, (r, r, r, r), mode="replicate"), kernel_size=k, stride=1)
        soft = F.avg_pool2d(F.pad(soft, (r, r, r, r), mode="replicate"), kernel_size=k, stride=1)
        soft = torch.maximum(soft, m.unsqueeze(1) * 0.0 + soft)      # keeps dtype and shape explicit
    return hard.squeeze(1), soft.squeeze(1).clamp(0.0, 1.0)


def zero_conditioning(conditioning):
    """What ComfyUI's Conditioning Zero Out does, for the negative the distilled image models never read."""
    import torch

    out = []
    for tensor, extra in conditioning:
        d = dict(extra)
        for key in ("pooled_output", "conditioning_lyrics"):
            if d.get(key) is not None:
                d[key] = torch.zeros_like(d[key])
        out.append([torch.zeros_like(tensor), d])
    return out
