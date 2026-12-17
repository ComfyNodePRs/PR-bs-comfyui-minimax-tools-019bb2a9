# BS H3 Stable Crop

Cuts a smoothly travelling window around a moving subject (a head, a sign,
a prop) for the refine; H3 Stable Stitch puts the result back.

## How to use
1. Connect the shot's frames to **images**.
2. Connect a mask of the subject, one per frame, to **mask**: NKD Face
   Mask, a SAM3 track or any roto. It can be rough.
3. Set **size**, **padding** and, for a zone, **aspect**.
4. Feed **crop** and **crop_mask** to the refine, **width** and
   **height** to the conditioning node, **track** to H3 Stable Stitch.

## Settings that matter
- **size**: longest side of the crop, a multiple of 32 (1024 by default).
  0 = native, nothing enlarged. Larger values enlarge with Lanczos.
- **padding**: window size as a multiple of the mask's. 1.8 around a face
  mask, 1.3 around a head mask, 1.3 to 1.6 around a sign or a prop.
- **smooth**: how smoothly it moves, a sigma in frames (0 = every frame).
- **scale**: `follow` grows and shrinks with the subject; `fixed size`
  keeps one window sized for the largest it gets.
- **aspect**: 1:1 for faces, 9:16 or 2:3 for a standing person, 16:9 or
  3:2 for a sign; `from the mask` picks the closest.
- **mask_expand**, **mask_feather** (advanced): grow and soften
  **crop_mask** outwards. **offset_y** -0.1 leaves room for hair.
- **max_enlarge** (advanced): caps the enlargement (4 to 6) for a zone
  that is very small in part of the shot. No effect with size 0.

## Outputs
- **crop**, **crop_mask**: the window and the subject's soft mask in it.
- **track**: for H3 Stable Stitch. **window**: the path on the shot.
- **width**, **height**: the crop's size, for the conditioning node.
- **enlarged_by**: the enlargement (1.0 = none). **info**: what was
  followed, window size, warnings.

## Tips
- **info** warns when the window grows larger than the crop (less detail
  comes back there): raise **size**.
- Keep **lock** (advanced) off unless the subject must hold still in the
  crop. Turn **leave_frame** on for a subject that leaves the frame.
