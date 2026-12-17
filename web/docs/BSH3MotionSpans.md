# BS H3 Motion Spans

Finds where a clip moves fast, which is where MiniMax H3 smears
("roping"). The stretches come out as text such as `30-52, 90-110` for the
spans field of NKD Temporal Crop, so only those moments are slowed down,
redrawn and stitched back (De-RoPE).

## How to use
1. Connect the clip's frames to **images**.
2. Leave **mode** on `auto (peak of the clip)` and run.
3. Check **plot**. If **passes** has one line, wire **spans** to NKD
   Temporal Crop. With several lines, run one pass per line, each fed
   with the frames the previous pass returned.

## Settings that matter
- **mode**: `auto` marks frames above 55 % of the clip's own peak, never
  below **threshold**. `absolute` uses **threshold** alone.
  `relative to clip` flags frames that move **multiplier** times more
  than the clip's median.
- **threshold**: motion energy, 0 to 1. In `auto` it is the floor (0.08
  leaves a walking shot alone). In `absolute` it is the line itself:
  place it just above the calm parts of the plot.
- **min_frames**, **pad_frames**, **merge_gap** (advanced): ignore short
  bursts, widen each span, join spans that are close.
- **first_frame_number** (advanced): 0 or 1, as the reading node counts.
- **every**, **context** (advanced): the values you will set on NKD
  Temporal Crop; used only to work out the slowed length.

## Outputs
- **spans**, **count**: all spans, for NKD Temporal Crop when they fit
  in one pass, and how many there are.
- **plot**: the motion graph with the threshold line.
- **info**: peak, threshold, spans and slowed length.
- **passes**: one spans text per pass that fits the trained length.
- **slowed_frames**: length of the slowed clip in a single pass.

## Tips
- On the slowed clock each redrawn frame is held 4 frames, and the model
  is trained up to 362: about 84 marked frames fit in one pass.
- No span means nothing to repair; **info** says so.
