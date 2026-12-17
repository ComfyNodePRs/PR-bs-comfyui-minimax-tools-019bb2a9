# BS H3 Pass Spans

Plans the slowed-clock passes of a masked redraw (a face refiner with
De-RoPE) and serves them one by one. It sits between the mask of what is
redrawn and NKD Temporal Crop: one node per pass.

## How to use
1. Connect the mask of what is redrawn, one per frame, to **mask** (for
   example the crop_mask of H3 Stable Crop).
2. Set **pass_index** to 1 for the first pass.
3. Leave **passes** at 0 and **spans** empty to redraw the whole clip in
   as few passes as fit. To redraw only fast stretches, paste the
   **passes** output of H3 Motion Spans into **spans**.
4. Wire the **spans** output to NKD Temporal Crop and the **mask** output
   to the context mask of the pass.
5. Add one node per further pass with **pass_index** 2, 3...; each pass
   starts from the frames the previous one returned.

## Settings that matter
- **pass_index**: which pass this node serves, from 1. A number above the
  pass count stops the node: bypass that pass or raise **passes**.
- **passes**: how many equal passes the clip is split into. 0 = as few
  as fit the trained length. Not used when **spans** is filled in.
- **spans**: empty for the whole clip, or one line per pass.
- **first_frame_number** (advanced): 0 or 1, as the reading node counts.
- **every**, **context** (advanced): the same values as on NKD Temporal
  Crop.

## Outputs
- **spans**: this pass's spans, for NKD Temporal Crop.
- **mask**: the mask, emptied outside this pass. The context frames that
  ride along stay as they are and tie the pass to its neighbours.
- **count**: how many passes there are.
- **slowed_frames**: about how long this pass's slowed clip gets.
- **info**: every pass with its slowed length; this one is marked.

## Tips
- Slowed down, a clip is four times longer, so it rarely fits the trained
  length (362 frames) in one go.
- **info** flags any pass over the trained length: use more passes.
