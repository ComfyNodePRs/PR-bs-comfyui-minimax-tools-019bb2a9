# BS H3 Anchor Frame

Picks the frame of a stable crop that deserves a still of its own: the one
where the subject is largest in the shot, so it has the most real detail
to start from. It sits after H3 Stable Crop; its frame is re-rendered with
H3-Image and comes back through H3 Anchor Insert.

## How to use
1. Connect **crop** and **track** from the same H3 Stable Crop.
2. Connect **crop_mask** too when the window has a fixed size.
3. Leave **pick** on `largest` and run.
4. Save the **frame** output and re-render it with H3-Image (up to 32 MP,
   same framing).
5. Wire **frame_idx** to H3 Anchor Insert.

## Settings that matter
- **pick**: `largest` takes the frame where the subject has the most
  pixels of its own. When the last frame, or else the first, is within
  3 % of the best it is taken instead, so the still can ride as
  last_frame or first_frame. `last frame`, `first frame` and
  `frame index` choose by hand.
- **index**: used by `frame index`; 0 is the first frame, -1 the last.
- **crop_mask**: needed for `largest` with `fixed size`, where the
  subject grows inside the crop and only the mask shows it.

## Outputs
- **frame**: the picked frame, to re-render as a still.
- **frame_idx**: its position in the clip, from 0.
- **info**: which frame was picked and how to connect the still.

## Tips
- Read **info**: it says whether the still goes to first_frame or
  last_frame, or that the frame is inside the clip. In that case cut the
  clip at that frame and refine each half towards it.
- Crop and track must come from the same H3 Stable Crop, or the node
  stops with an error.
