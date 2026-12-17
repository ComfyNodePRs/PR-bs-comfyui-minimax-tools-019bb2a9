# BS H3 Image Split Grid

Cuts a sheet into its panels, left to right and top to bottom, as one batch.
Use it after an H3-Image storyboard or character sheet: the panels become keyframes or references for MiniMax H3 video.

## How to use
1. Connect the decoded sheet to **image**.
2. Set **rows** and **columns** to the grid of the sheet.
3. Run, and check the first and last panel.
4. Send **panels** on: as first and last frame, as guides, or as reference pictures.

## Settings that matter
- **rows** / **columns**: must match the sheet, or panels come out cut through the middle.
- **trim** (advanced): the fraction of each cell removed on every side, to drop the gutters between panels. Raise it a little if gutter lines remain at the edges of the panels.

## Outputs
- **panels**: every panel as one batch, all the same size.
- **count**: how many panels.
- **width**, **height**: the size of one panel.

## Tips
- The grid is cut in equal cells: ask the model for equal panels (the storyboard task of H3 Image Task Prompt does).
- To bring a panel to the video canvas, resize it with Lanczos to the width and height of H3 Plan, cropping to fill.
