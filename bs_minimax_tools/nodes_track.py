# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Tracking nodes: a steady crop around a moving subject (a head, a person, a sign, a prop) for MiniMax H3 to refine, its way back,
and the anchor still that the refine of a crop can lean on."""
from __future__ import annotations

from . import h3_track as track
from . import lanczos

CATEGORY_QUALITY = "Bone-Studio/MiniMax H3/Quality"


def _fit(images, size):
    """A batch of pictures brought to `size` (a side, or (width, height)) with Lanczos."""
    import torch

    w, h = track._wh(size)
    if images.shape[1] == h and images.shape[2] == w:
        return images
    out = [lanczos.resize(images[i:i + track.CHUNK].movedim(-1, 1).float(), w, h).movedim(1, -1).clamp(0.0, 1.0)
           for i in range(0, images.shape[0], track.CHUNK)]
    return torch.cat(out, 0).to(images.dtype)


class BSH3StableCrop:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The shot, as frames."}),
                "mask": ("MASK", {"tooltip": "What to follow, one mask per frame in the shot's own space: NKD Face Mask, a SAM3 track, any roto. "
                                             "Only its position and size are read here, so it can be rough. A single mask keeps the window still."}),
                "size": ("INT", {"default": 1024, "min": 0, "max": 4096, "step": 32,
                                 "tooltip": "Longest side of the crop, a multiple of 32 (the side of the square when aspect is 1:1). This is the scale control: "
                                            "0 = native, the window at its own pixel size (moved up to a multiple of 32), with no invented pixels; a larger number "
                                            "enlarges what the model sees, with Lanczos."}),
                "padding": ("FLOAT", {"default": 1.8, "min": 0.25, "max": 6.0, "step": 0.05,
                                      "tooltip": "Size of the window as a multiple of the mask's own. Around a face mask, 1.8 takes in the whole head with its hair; "
                                                 "around a head mask, 1.3 is enough; around a sign, a logo or a prop, 1.3 to 1.6 leaves the context the model needs. "
                                                 "Below 1 the window takes in only a part of what the mask follows (the windscreen of a tracked vehicle, the chest of "
                                                 "a tracked person): offset_x and offset_y choose which part."}),
                "smooth": ("FLOAT", {"default": 6.0, "min": 0.0, "max": 48.0, "step": 0.5,
                                     "tooltip": "How smoothly the square travels and changes size, as a sigma in frames. The square follows the subject's overall move, not every "
                                                "frame: the small vibrations of the shot stay inside the crop as they are instead of becoming a jitter of everything else. "
                                                "0 follows the mask frame by frame."}),
                "scale": (list(track.SCALE_MODES), {"default": track.SCALE_FOLLOW,
                                                    "tooltip": "'follow' lets the square grow and shrink slowly with the subject as it comes closer or walks away. "
                                                               "'fixed size' keeps one square for the whole clip, sized for the largest the subject gets."}),
                "lock": ("BOOLEAN", {"default": False,
                                     "tooltip": "Off (recommended): the square travels smoothly and the subject keeps its own small movements inside it, as in the shot. "
                                                "On: the subject's quick motion is read from its pixels and the square moves with it, holding the subject still in the crop."}),
                "mask_expand": ("INT", {"default": 16, "min": -256, "max": 256,
                                        "tooltip": "Grows the crop_mask output beyond the subject's outline, in pixels of the crop, so the mask never cuts along it."}),
                "mask_feather": ("INT", {"default": 32, "min": 0, "max": 256,
                                         "tooltip": "Fades the crop_mask output out over this many pixels beyond its grown edge. The feather goes outwards: the subject stays fully covered."}),
                "offset_x": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.01, "tooltip": "Moves the window sideways by this fraction of the subject's size."}),
                "offset_y": ("FLOAT", {"default": 0.0, "min": -1.0, "max": 1.0, "step": 0.01,
                                       "tooltip": "Moves the window up (negative) or down by this fraction of the subject's size. A face mask stops at the brow: -0.1 leaves room for the hair."}),
            },
            "optional": {
                "aspect": ([track.ASPECTS[0], track.ASPECT_AUTO] + list(track.ASPECTS[1:]),
                           {"default": track.ASPECTS[0],
                            "tooltip": "Shape of the window, width:height. 1:1 is the square of the face refiner. For a zone of the shot pick the shape of "
                                       "what you follow (a standing person 9:16 or 2:3, a sign or a logo 16:9 or 3:2), or 'from the mask' to take the "
                                       "closest one to the mask's own shape. `size` is the longest side."}),
                "leave_frame": ("BOOLEAN", {"default": False,
                                            "tooltip": "For a subject that leaves or enters the frame. Off: the window stays inside the picture, so a subject cut "
                                                       "by the edge slides inside the crop. On: the part the edge hides is worked out from the subject's own "
                                                       "proportions and growth, and the window follows it beyond the edge; what falls outside the picture is "
                                                       "filled by mirroring and is never pasted back."}),
                "max_enlarge": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 32.0, "step": 0.5,
                                          "tooltip": "The most the crop may enlarge the shot's pixels; 0 = no limit. A zone that is very small in the shot "
                                                     "(far away) would be blown up many times and the model would invent its detail. With a limit the window "
                                                     "stops shrinking at size / max_enlarge and keeps more of the surroundings instead. With scale 'follow', "
                                                     "H3 Stable Stitch also fades the paste out on the frames where the zone would need more than this, and "
                                                     "leaves the shot as it is where it would need twice as much. 4 to 6 is a sensible limit. It has no "
                                                     "effect with size 0."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", track.TRACK_TYPE, "MASK", "INT", "INT", "FLOAT", "STRING")
    RETURN_NAMES = ("crop", "crop_mask", "track", "window", "width", "height", "enlarged_by", "info")
    OUTPUT_TOOLTIPS = ("The window around the subject, one picture per frame.", "The mask inside the crop, grown and faded outwards: the base of the context mask of the refine and of the paste.",
                       "The window of every frame, for H3 Stable Stitch.", "The window drawn on the shot, frame by frame: preview it over the video to see how it travels.",
                       "Width of the crop in pixels: wire it to the width of the conditioning node.", "Height of the crop in pixels.",
                       "How much the crop was enlarged over the shot's own pixels (1.0 = none).",
                       "What was followed and how much trembling the smoothing kept out of the window's path.")
    FUNCTION = "crop"
    CATEGORY = CATEGORY_QUALITY
    DESCRIPTION = ("Cuts a window of context around a subject (a head, a face, a whole person, a sign, a logo, a prop) that travels and changes size "
                   "smoothly, the way a hand-made tracking window does: it follows the subject's overall move, not every frame, so the frame-to-frame "
                   "trembling of a detector never reaches the crop and the small vibrations of the shot stay as they are. The crop is enlarged with "
                   "Lanczos, never with an upscale model, which flattens the texture the refine builds on. Refine it (partial denoise with or "
                   "without a reference, slowed clock) and bring it back with H3 Stable Stitch, which undoes each "
                   "frame's window exactly and pastes through the subject's mask. A square by default; `aspect` gives the window another shape.")

    def crop(self, images, mask, size, padding, smooth, scale, lock, mask_expand, mask_feather, offset_x, offset_y,
             aspect=track.ASPECTS[0], leave_frame=False, max_enlarge=0.0, **retired):
        # **retired: a workflow from before may still wire `upscale_model`. It is taken and left out: the crop is enlarged with Lanczos.
        n, h, w, _ = images.shape
        if tuple(mask.shape[-2:]) != (h, w):
            raise ValueError("the mask is %dx%d and the frames %dx%d: connect a mask made from these same frames" % (mask.shape[-1], mask.shape[-2], w, h))
        seen = track._per_frame(track.mask_boxes(mask), n)
        boxes, completed = track.complete_boxes(seen, w, h) if leave_frame else (seen, 0)
        name = track.pick_aspect(seen) if aspect == track.ASPECT_AUTO else aspect
        ratio = track.aspect_ratio(name)
        path, dims, shape = track.plan_window(boxes, w, h, size, ratio, padding, smooth, scale, offset_x, offset_y, inside=not leave_frame)
        asked, weights = path, None
        if max_enlarge > 0 and size > 0:
            path, weights = track.limit_enlarge(path, max(dims), max_enlarge, w, h, shape, inside=not leave_frame, fade=scale == track.SCALE_FOLLOW)
        limit_note = track.describe_limit(asked, path, weights, max(dims), max_enlarge) if (max_enlarge > 0 and size > 0) else ""
        if lock:
            path = track.lock_path(images, mask, path, smooth, aspect=shape, inside=not leave_frame)
        side = max(p[2] for p in path)
        crop = track.crop_frames(images, path, dims, shape)             # one Lanczos read from the shot's own pixels
        crop_mask = track.shape_mask(track.crop_mask(mask, path, dims, shape), mask_expand, mask_feather)
        data = track.make_track(path, w, h, dims, mask, shape, weights)
        info = track.describe_track(data, track.path_report(boxes, path))
        if retired.get("upscale_model") is not None:
            info += "\nan upscale model is connected: it is not used any more, the crop is enlarged with Lanczos"
        if limit_note:
            info += "\n" + limit_note
        if aspect == track.ASPECT_AUTO:
            info += "\nwindow shape from the mask: %s" % name
        if leave_frame:
            info += "\nleave_frame: %d frame(s) where the edge of the picture cuts the subject, completed from its proportions" % completed
        return (crop, crop_mask, data, track.window_mask(path, w, h, shape), dims[0], dims[1], float(max(dims) / side), info)


class BSH3StableStitch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The original shot, the same frames H3 Stable Crop received (or that shot enlarged, with the same proportions)."}),
                "crop": ("IMAGE", {"tooltip": "The refined crop, one picture per frame. Any size with the window's proportions: it is brought to each frame's "
                                              "window with antialiasing."}),
                "track": (track.TRACK_TYPE, {"tooltip": "From H3 Stable Crop."}),
                "expand": ("INT", {"default": 16, "min": -256, "max": 256, "tooltip": "Grows (or shrinks) the paste mask, in pixels of the crop."}),
                "feather": ("INT", {"default": 48, "min": 0, "max": 256,
                                    "tooltip": "Fades the paste out over this many crop pixels beyond the mask's edge. It goes outwards: the subject is pasted whole and the join "
                                               "is lost in its surroundings. Set it to 0 if the mask you connect is already soft."}),
                "time_smooth": ("INT", {"default": 2, "min": 0, "max": 12,
                                        "tooltip": "Averages the paste mask with this many frames on each side. It is done inside the crop, where the subject sits still, "
                                                   "so the edge stops boiling without lagging behind the motion."}),
                "border": ("INT", {"default": 16, "min": 0, "max": 256, "tooltip": "Fades the paste out over this many crop pixels at the window's edge, so the window never shows."}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "What to paste, in crop space (the crop_mask output, or a head mask made on the crop). Without it, the mask H3 Stable Crop followed is used."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("images", "paste_mask")
    OUTPUT_TOOLTIPS = ("The shot with the refined subject in place.", "Where the paste landed, in the shot's own space.")
    FUNCTION = "stitch"
    CATEGORY = CATEGORY_QUALITY
    DESCRIPTION = ("Puts the refined crop of H3 Stable Crop back on the shot, through the same window frame by frame, so the motion the crop "
                   "removed returns exactly. Only what the paste mask covers is replaced, with a soft edge: with a partial denoise that leaves "
                   "the surroundings alone, the join does not show.")

    def stitch(self, images, crop, track, expand, feather, time_smooth, border, mask=None):
        from . import h3_track as T

        n, h, w, _ = images.shape
        path = T.path_for(track, w, h)
        ch, cw = int(crop.shape[1]), int(crop.shape[2])
        shape = T.track_aspect(track)
        if abs(cw * shape[1] - ch * shape[0]) > 0.03 * max(cw * shape[1], ch * shape[0]):
            raise ValueError("the crop is %dx%d and the window H3 Stable Crop made is %s: keep the crop's proportions through the refine"
                             % (cw, ch, "square" if shape[0] == shape[1] else "%.2f:1" % (shape[0] / shape[1])))
        if mask is None:
            if track.get("mask") is None:
                raise ValueError("this track carries no mask: connect the paste mask")
            mask = T.crop_mask(track["mask"], track["path"], (cw, ch), shape)
        elif mask.shape[-1] != cw or mask.shape[-2] != ch:
            import torch.nn.functional as F
            mask = F.interpolate(mask.reshape((-1, 1) + tuple(mask.shape[-2:])).float(), size=(ch, cw), mode="bilinear", align_corners=False).squeeze(1)
        mask = T.shape_mask(mask, expand, feather, time_smooth)
        if track.get("weight"):                            # the fade of max_enlarge: frames where the zone was too small to redraw keep the shot
            import torch
            weight = torch.tensor(T._per_frame(track["weight"], n), dtype=mask.dtype, device=mask.device).reshape(-1, 1, 1)
            mask = (mask if mask.shape[0] == n else mask[:1].expand(n, -1, -1)) * weight
        out, alpha = T.stitch_frames(images, crop, path, mask, border, shape)
        return (out, alpha)


class BSH3AnchorFrame:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "crop": ("IMAGE", {"tooltip": "The crop output of H3 Stable Crop."}),
                "track": (track.TRACK_TYPE, {"tooltip": "From H3 Stable Crop: the window of every frame says how many pixels of the shot the subject has."}),
                "pick": (list(track.ANCHOR_PICKS), {"default": track.ANCHOR_LARGEST,
                                                    "tooltip": "'largest' takes the frame where the subject has the most pixels of its own in the shot (the "
                                                               "window's area inside the picture, times how much of the crop the subject fills when crop_mask "
                                                               "is connected). When the last frame, or else the first, is within 3 % of the best it is taken "
                                                               "instead: an end frame rides as last_frame or first_frame."}),
                "index": ("INT", {"default": 0, "min": -9999, "max": 9999, "tooltip": "Used by 'frame index': 0 is the first frame, -1 the last."}),
            },
            "optional": {
                "crop_mask": ("MASK", {"tooltip": "The crop_mask output of H3 Stable Crop. Needed for 'largest' when the window has a fixed size: there the "
                                                  "subject grows inside the crop, and only the mask shows it."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT", "STRING")
    RETURN_NAMES = ("frame", "frame_idx", "info")
    OUTPUT_TOOLTIPS = ("The frame to re-render as a still: save it, take it through H3-Image at up to 32 MP, and bring it back with H3 Anchor Insert.",
                       "Its position in the clip, counted from 0: wire it to H3 Anchor Insert.",
                       "Which frame was picked and how to connect the still.")
    FUNCTION = "pick_frame"
    CATEGORY = CATEGORY_QUALITY
    DESCRIPTION = ("Picks the frame of a stable crop that deserves a still of its own: the one where the subject is largest in the shot, so it has "
                   "the most real detail to start from. Re-render that frame with H3-Image (up to 32 MP, then back to the crop's size) and give it "
                   "to the video model as a keyframe: the refine of the whole clip then leans on a clean picture of the subject instead of "
                   "inventing its detail frame by frame.")

    def pick_frame(self, crop, track, pick, index, crop_mask=None):
        from . import h3_track as T

        n = int(crop.shape[0])
        path = list(track["path"])
        if len(path) != n:
            raise ValueError("the crop has %d frames and the track %d: connect the crop and the track of the same H3 Stable Crop" % (n, len(path)))
        coverage = None
        if crop_mask is not None:
            coverage = [float(v) for v in crop_mask.reshape(crop_mask.shape[0], -1).float().mean(1).tolist()]
        scores = T.anchor_scores(path, track["width"], track["height"], T.track_aspect(track), coverage)
        i = T.pick_anchor(scores, pick, index)
        return (crop[i:i + 1], i, T.describe_anchor(i, scores))


class BSH3AnchorInsert:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "crop": ("IMAGE", {"tooltip": "The crop output of H3 Stable Crop: the clip the model will refine."}),
                "frame_idx": ("INT", {"default": -1, "min": -9999, "max": 9999,
                                      "tooltip": "Where the still belongs, counted from 0 (-1 = the last frame): the frame_idx output of H3 Anchor Frame."}),
            },
            "optional": {
                "anchor": ("IMAGE", {"tooltip": "The re-rendered still of the anchor frame, at any size with the crop's proportions (a 32 MP picture is fine). "
                                                "While nothing is connected (or the loader is bypassed) the crop passes as it is and no keyframe is set: "
                                                "the workflow runs as a plain refine."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("crop", "first_frame", "last_frame", "anchor", "info")
    OUTPUT_TOOLTIPS = ("The crop with that frame replaced by the still: encode this one, so the partial denoise starts from the clean frame too.",
                       "The still, only when it belongs to the first frame of the clip: wire it to first_frame of MiniMax H3 Image to Video.",
                       "The still, only when it belongs to the last frame: wire it to last_frame of MiniMax H3 Image to Video. Wire both outputs: "
                       "the one that does not apply stays empty.",
                       "The still at the crop's size, wherever it belongs: the image of Add Guide for MiniMax H3 (frame_idx -1 is the same as last_frame; "
                       "in the middle of a clip it holds its own frame alone).",
                       "Where the still went and which output carries it.")
    FUNCTION = "insert"
    CATEGORY = CATEGORY_QUALITY
    DESCRIPTION = ("Brings a re-rendered still back to the size of the stable crop and puts it in its frame of the clip. The same still goes to the "
                   "video model as a keyframe, so the refine starts from it and holds on to it: first_frame and last_frame carry it when the anchor "
                   "is an end of the clip, and stay empty otherwise.")

    def insert(self, crop, frame_idx, anchor=None):
        import torch

        n, h, w, _ = crop.shape
        i = frame_idx if frame_idx >= 0 else n + frame_idx
        if not 0 <= i < n:
            raise ValueError("frame_idx %d is outside the crop's %d frames" % (frame_idx, n))
        if anchor is None:
            return (crop, None, None, None, "no still connected: the crop passes as it is and no keyframe is set")
        ah, aw = int(anchor.shape[1]), int(anchor.shape[2])
        if abs(aw * h - ah * w) > 0.03 * max(aw * h, ah * w):
            raise ValueError("the still is %dx%d and the crop %dx%d: different proportions. Re-render the frame H3 Anchor Frame gives, without "
                             "changing its shape" % (aw, ah, w, h))
        still = _fit(anchor[:1, ..., :3], (w, h)).to(crop.dtype)
        out = torch.cat([crop[:i], still.to(crop.device), crop[i + 1:]], 0)
        where = "frame %d of %d" % (i + 1, n)
        if i == n - 1 and n > 1:
            info = "still (%dx%d) placed at %s, the last one: it rides as last_frame" % (aw, ah, where)
        elif i == 0:
            info = "still (%dx%d) placed at %s, the first one: it rides as first_frame" % (aw, ah, where)
        else:
            info = ("still (%dx%d) placed at %s, inside the clip: first_frame and last_frame stay empty. Better: cut the clip at this frame "
                    "and refine each half towards it. `anchor` into Add Guide for MiniMax H3 with frame_idx %d holds that frame alone, and "
                    "only on a guide position (a multiple of 17)" % (aw, ah, where, i))
        return (out, still if i == 0 else None, still if (i == n - 1 and n > 1) else None, still, info)


class BSH3ReverseClip:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"images": ("IMAGE", {"tooltip": "A clip, as frames."})},
            "optional": {
                "mask": ("MASK", {"tooltip": "A mask per frame, reversed with the clip. A single mask passes as it is."}),
                "audio": ("AUDIO", {"tooltip": "The clip's sound, played backwards so it stays in step with the picture."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK", "AUDIO")
    RETURN_NAMES = ("images", "mask", "audio")
    OUTPUT_TOOLTIPS = ("The frames in reverse order.", "The mask in reverse order (empty when none was connected).",
                       "The sound backwards (nothing when none was connected).")
    FUNCTION = "reverse"
    CATEGORY = CATEGORY_QUALITY
    DESCRIPTION = ("Plays a clip backwards, with its mask and its sound. Use it twice around a refine to run it backwards in time: the clip's last "
                   "frame becomes the first frame the model starts from, which is how a model that only takes a first frame can lean on a still "
                   "of the end of the shot. Reverse the result again before H3 Stable Stitch.")

    def reverse(self, images, mask=None, audio=None):
        import torch
        from . import h3_track as T

        if mask is None:
            mask = torch.zeros(tuple(images.shape[:3]), dtype=torch.float32)
        elif mask.ndim == 3 and mask.shape[0] > 1:
            mask = mask.flip(0)
        return (images.flip(0), mask, T.reverse_audio(audio))


NODE_CLASS_MAPPINGS = {
    "BSH3StableCrop": BSH3StableCrop,
    "BSH3StableStitch": BSH3StableStitch,
    "BSH3AnchorFrame": BSH3AnchorFrame,
    "BSH3AnchorInsert": BSH3AnchorInsert,
    "BSH3ReverseClip": BSH3ReverseClip,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "BSH3StableCrop": "BS H3 Stable Crop",
    "BSH3StableStitch": "BS H3 Stable Stitch",
    "BSH3AnchorFrame": "BS H3 Anchor Frame",
    "BSH3AnchorInsert": "BS H3 Anchor Insert",
    "BSH3ReverseClip": "BS H3 Reverse Clip",
}
