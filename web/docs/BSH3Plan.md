# BS H3 Plan

Turns a duration in seconds and an aspect ratio into a canvas and a length
that MiniMax H3 accepts. It sits at the start of a graph and feeds the
width, height and length of the generation node and the prompt.

## How to use
1. Set **seconds** to the duration you want.
2. Pick **aspect**. For a ratio not in the list choose `custom` and type
   it in **custom_aspect** (W:H). Choose `from image` and connect
   **image** to take the proportions of a first frame.
3. Pick **tier** for the size of the canvas.
4. Connect **width**, **height** and **length** to MiniMax H3 Image To
   Video (or the node that makes your latent).
5. Connect **length** or **duration_text** to the prompt node.

## Settings that matter
- **seconds**: moved onto H3's 17k+5 frame grid at 24 fps
  (5 s gives 124 frames, 5.17 s).
- **tier**: the canvas by its short edge. `final (768)` is the model's
  native size. `draft (480)` and `preview (384)` are for fast look-dev
  passes. `HD`, `2K`, `QHD` and `4K` are high-resolution sizes for passes
  over an approved take (16:9: 1920x1088, 2048x1152, 2560x1440,
  3840x2176). Changing the canvas changes picture, audio and dialogue.
- **rounding** (advanced): how the duration lands on the grid:
  `nearest`, `up` or `down`.

## Outputs
- **width**, **height**: the canvas, in multiples of 32.
- **length**: frames on the 17k+5 grid.
- **seconds**: the real duration of that length.
- **duration_text**: the S.SS value the FL2VA and L2VA instruction lines
  need.
- **info**: size, frames, latent frames, audio ticks and megapixels.

## Tips
- Read the notes in **info**: they warn when the length is outside the
  trained range (above 362 frames, about 15 s) or the size is above 768.
- With `from image` and nothing connected to **image** the node stops
  with an error.
