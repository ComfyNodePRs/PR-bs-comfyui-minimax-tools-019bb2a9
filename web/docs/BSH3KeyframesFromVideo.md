# BS H3 Keyframes From Video

A draft-to-final helper: takes frames of a low-resolution draft at
positions that are legal guide anchors (multiples of 17) and hands them out
one per output. It sits between the decoded draft and the guide slots of
NKD MiniMax Guides.

## How to use
1. Connect the decoded draft to **images**.
2. Set **length** to the final clip's length (0 = same as the draft).
3. Set the spacing with **every_blocks** and **max_keyframes**.
4. Connect **frame_1**, **frame_2**... to the guide slots of NKD MiniMax
   Guides and type the numbers of **positions** into its position widgets.
5. Release the guides early (until about 0.85) so the final pass redraws
   the detail.

## Settings that matter
- **every_blocks**: one keyframe every N blocks of 17 frames. 2 = every
  34 frames (about 1.4 s).
- **max_keyframes**: the spacing grows until no more than this many remain.
- **include_last**: also take the last frame of the clip.
- **positions** (advanced): explicit positions instead of the regular
  spacing: seconds, `34f`, `end`. They are snapped to multiples of 17.
- **width**, **height** (advanced): resize the keyframes to the final
  canvas (crop to fill). 0 = keep the draft size. Set both.

## Outputs
- **keyframes**: all picked frames as one batch.
- **frame_1** to **frame_6**: one frame each; outputs beyond **count**
  are empty.
- **positions**: the guide positions, as text.
- **count**: how many keyframes there are.
- **info**: each output with its position, its time and the draft frame
  it came from.

## Tips
- With a different final length, frames are taken at the same time.
- The final passes through these frames and is free between them. To keep
  the draft's own take frame by frame, enlarge the whole draft with
  Lanczos and redraw every frame instead.
