# BS H3 Conform Video

Makes any clip legal for MiniMax H3: 24 fps, a 17k+5 frame count, a
canvas in multiples of 32 and the sound cut or padded to match. Use it
before reference videos, masked edits, structure videos and guides.

## How to use
1. Connect a loaded video to **video**, or frames to **images**. Connect
   **audio** only to replace the video's own sound.
2. Leave **canvas** on `from clip aspect` and pick the **tier**.
3. Choose **fit** for clips whose shape differs from the canvas.
4. Use **images**, **audio**, **width**, **height** and **length** in the
   rest of the graph, and **duration_text** in the prompt.

## Settings that matter
- **length_mode**: how the frame count lands on the grid: `nearest`,
  `trim down`, or `pad up (hold last frame)`.
- **canvas**: `from clip aspect` builds the legal canvas for the clip's
  proportions; `keep size` only fixes fps and length;
  `custom width/height` uses **width** and **height** (advanced).
- **tier**: size for `from clip aspect`, by the short edge. Above 768 these
  are the high-resolution sizes (16:9: 1920x1088 to 3840x2176).
- **fit**: `crop (fill)`, `pad (letterbox)` or `stretch`.
- **target_frames** (advanced): forces a length, moved up to 17k+5;
  shorter clips hold their last frame. 0 = from the clip.
- **source_fps** (advanced): the rate of **images**. Ignored with
  **video**, which carries its own.

## Outputs
- **images**: the conformed frames.
- **audio**: the sound, at the same length.
- **width**, **height**, **length**: the new canvas and frame count.
- **duration_text**: the S.SS duration for the prompt.
- **info**: before and after, and what was retimed, trimmed or held.

## Tips
- The retiming selects frames: speed does not change. Resizing is
  Lanczos, in both directions.
- `keep size` leaves the canvas as it is, which may not be a multiple
  of 32.
