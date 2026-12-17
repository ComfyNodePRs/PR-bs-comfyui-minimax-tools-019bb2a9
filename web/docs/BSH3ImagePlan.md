# BS H3 Image Plan

Gives you a legal canvas for MiniMax H3-Image: a width and a height from an aspect ratio and a megapixel target, both in multiples of 32.
Use it for text to image: its width and height go to H3 Image Encode.

## How to use
1. Pick the model in **family**.
2. Choose the **aspect** of the picture.
3. Set **megapixels**, or leave it at 0 for the model's native size.
4. Connect **width** and **height** to the same inputs of H3 Image Encode.
5. Read the info on the node: the size, the exact ratio and the sampling settings for that model.

## Settings that matter
- **family**: h3-image is MiniMax H3-Image. p-h3-image is the distilled image model on the H3 video transformer. h3-video still is one frame from the video models (768 px short edge when megapixels is 0).
- **megapixels**: 0 = native, 16 MP for H3-Image. Work from 8 MP up; 32 MP is the top of the useful range. 1 MP = 1024 x 1024.
- **custom_width** / **custom_height** (advanced): set both to use that exact size instead. It is rounded to multiples of 32.

## Outputs
- **width**, **height**: the canvas, for H3 Image Encode.
- **megapixels**: the size of the canvas you got.
- **aspect**: the name of the ratio.
- **info**: canvas, sampling recipe, conditioning node and any warning.

## Tips
- A "warn" line in the info means the size is outside the model's useful range: below it detail goes soft, above it expect repeats and a lot of memory.
- For an edit use H3 Image Prepare instead: it sizes the picture you edit and gives the canvas that goes with it.
