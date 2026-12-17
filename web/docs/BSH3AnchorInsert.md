# BS H3 Anchor Insert

Brings a re-rendered still back to the size of the stable crop, puts it in
its frame of the clip and hands it out as a keyframe for the video model.
It sits between H3 Stable Crop (with H3 Anchor Frame) and the refine.

## How to use
1. Connect the crop of H3 Stable Crop to **crop**.
2. Wire **frame_idx** from H3 Anchor Frame.
3. Connect the re-rendered still to **anchor** (any size with the crop's
   proportions; a 32 MP picture is fine).
4. Encode the **crop** output for the refine.
5. Wire **first_frame** and **last_frame** to the same inputs of MiniMax
   H3 Image To Video. The one that matches the still's place carries it;
   the other stays empty.

## Settings that matter
- **frame_idx**: where the still belongs, counted from 0; -1 is the last
  frame.
- **anchor**: while nothing is connected (or its loader is bypassed) the
  crop passes as it is and no keyframe is set, so the same graph runs as
  a plain refine.

## Outputs
- **crop**: the crop with that frame replaced by the still, so the partial
  denoise starts from the clean frame too.
- **first_frame**: the still, only when it belongs to the first frame.
- **last_frame**: the still, only when it belongs to the last frame.
- **anchor**: the still at the crop's size, wherever it belongs: the image
  for Add Guide for MiniMax H3.
- **info**: where the still went and which output carries it.

## Tips
- The still is resized with Lanczos.
- A still of another shape stops the node: re-render the frame without
  changing its proportions.
- In the middle of a clip both end outputs stay empty. Better: cut the
  clip at that frame and refine each half towards it.
