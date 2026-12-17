# BS H3 Image Prepare

Brings the picture you are going to edit to a megapixel target on the 32 px grid and returns the canvas size that goes with it.
It comes first in an edit: the picture goes to picture_1 of H3 Image MultiReference, the size to H3 Image Encode.

## How to use
1. Connect the picture you want to edit to **image**.
2. Set **megapixels**: 16 is the model's native size.
3. Leave **aspect** on keep, or choose a ratio to crop or pad the picture to it.
4. Connect the **image** output to picture_1 of H3 Image MultiReference.
5. Connect **width** and **height** to H3 Image Encode.

## Settings that matter
- **megapixels**: 16 MP is native and what the official edit workflow uses. 8 MP is the smallest worth using.
- **aspect**: keep leaves the picture's own shape (only a few pixels are cropped to reach the grid). Any other ratio changes the shape.
- **fit**: only used when the aspect changes: crop (fill), pad (letterbox) or stretch.
- **allow_upscale** (advanced): on, a smaller picture is enlarged to the target with Lanczos. Off, it keeps its size and is only snapped to multiples of 32.

## Outputs
- **image**: the prepared picture, for picture_1 of H3 Image MultiReference.
- **width**, **height**: its size, for H3 Image Encode.
- **info**: the size before and after, in pixels and megapixels.

## Tips
- The info warns when the result is below 8 MP: edit at 8 MP or more, 16 MP when the result matters.
- Editing a picture you generated: never reuse the seed that made it. The same noise on the same canvas comes back as coloured speckle.
- Any enlargement before an edit is Lanczos, never an upscale model: that flattens the texture the next render builds on.
