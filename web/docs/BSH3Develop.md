# BS H3 Develop

The finishing grade for the decoded picture: a tone curve that lifts the
crushed shadows and opens the midtones of MiniMax H3 decodes, your own
grade, and a .cube LUT. It is the last node of a graph, after the last
decode and before the save.

## How to use
1. Connect the decoded frames to **images**.
2. Leave **curve** on `v3 (default)` and **strength** at 1.
3. Adjust **exposure**, **contrast** and **saturation** if needed.
4. Open the advanced settings for shadows, highlights, white balance and
   the LUT.
5. Connect **images** to your save or output node.

## Settings that matter
- **curve**: the tone curve on L*. `v3` lifts the shadows without
  touching colour; `v2` is brighter in the mids; `none` skips it;
  `custom` reads **custom_curve** (points as in:out, 0-100).
- **strength**: how much of the curve is applied.
- **exposure**: stops, in linear light, before the curve.
- **contrast**: an S-curve around mid grey that never clips.
- **saturation**: 0 is black and white, 1 leaves colour as it is.
- **shadows**, **highlights** (advanced): pure black and white stay put.
- **temperature**, **tint** (advanced): warm or cool, magenta or green.
- **lut** (advanced): a .cube file from ComfyUI's `models/luts` or this
  pack's `luts` folder, made for Rec.709 / sRGB. **lut_path** takes a full
  path instead. **lut_strength** mixes it in.
- **lut_order** (advanced): a look LUT goes `after the grade`; a technical
  conversion goes `before the grade`.

## Outputs
- **images**: the developed frames.
- **info**: the curve, the grade and the LUT that were applied.

## Tips
- Apply it once, at the end. Never between two generation passes.
- With the curve on `none`, every control neutral and no LUT, the
  picture comes out untouched.
- `bs_warm_print.cube` in the pack's `luts` folder is a sample look.
