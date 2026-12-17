# BS H3 Guide Positions

Turns times in seconds into guide frame positions that are legal for
MiniMax H3: multiples of 17, at least 17 frames apart. It takes the length
from H3 Plan and feeds the position of each guide.

## How to use
1. Connect **length** from H3 Plan (or type the clip length in frames).
2. Type the guide times in **times**, comma separated:
   `0, 2.5, end`.
3. Leave **snap** on.
4. For NKD MiniMax Guides, read **positions** and type the numbers into
   its position widgets (they take no wire).
5. For core Add Guide nodes, connect **pos_1**, **pos_2**... to their
   frame_idx.

## Settings that matter
- **times**: bare numbers are seconds, `36f` is a frame, `end` is the
  last frame.
- **snap**: moves each anchor to the nearest multiple of 17, where H3
  starts a video token. The last frame is never moved. Turn it off only
  if you need the raw frames.

## Outputs
- **positions**: all positions as text, comma separated.
- **count**: how many positions there are.
- **pos_1** to **pos_6**: one position each. Unused ones repeat the last
  position.
- **info**: each time, the frame it became and whether it was snapped
  or dropped.

## Tips
- Two times that snap to the same frame, or closer than 17 frames, keep
  only the first: **info** says which one was dropped.
- Only six positions have their own output; all of them are in
  **positions**.
- An empty **times** stops the node with an error.
