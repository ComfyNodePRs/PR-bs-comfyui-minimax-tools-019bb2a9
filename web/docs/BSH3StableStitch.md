# BS H3 Stable Stitch

Puts the refined crop of H3 Stable Crop back on the shot, through the same
window frame by frame, so the motion the crop removed returns exactly. Only
what the paste mask covers is replaced, with a soft edge. It is the last
node of a face or zone refiner.

## How to use
1. Connect the original shot to **images**: the same frames H3 Stable
   Crop received (or that shot enlarged, with the same proportions).
2. Connect the refined clip to **crop**.
3. Connect **track** from H3 Stable Crop.
4. Optionally connect a paste **mask** in crop space (the crop_mask
   output, or a head mask made on the crop).
5. Send **images** to the next step or the save node.

## Settings that matter
- **expand**: grows (or shrinks) the paste mask, in crop pixels.
  16 by default.
- **feather**: fades the paste out beyond the mask's edge, outwards, so
  the subject is pasted whole. 48 by default. Set 0 if your mask is
  already soft.
- **time_smooth** (advanced): averages the mask over this many frames on
  each side, so the edge stops boiling.
- **border** (advanced): fades the paste at the window's edge so the
  window never shows.

## Outputs
- **images**: the shot with the refined subject in place.
- **paste_mask**: where the paste landed, in the shot's own space.

## Tips
- Keep the crop's proportions through the refine: a crop of another shape
  stops the node with an error. Its size may change.
- Without **mask**, the mask H3 Stable Crop followed is used.
- A partial denoise that leaves the surroundings alone keeps the join
  invisible. Check the edge in motion, not on a single frame.
