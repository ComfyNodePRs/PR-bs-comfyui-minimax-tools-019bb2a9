# BS H3 Base Prompt (older)

Builds the base MiniMax H3 prompt for text, first frame, first and last frame or last frame. It is kept so older workflows load; for new work use H3 Prompt, which writes the same prompt from plain words. This node writes the instruction line with the real duration, then `integrated_multimodal_description`, `overall_soundscape` and `non_diegetic_music`, for MiniMax H3 Image To Video or a CLIP Text Encode.

## How to use
1. Choose `mode` for the frames you anchor in MiniMax H3 Image To Video.
2. Connect `length` from H3 Plan.
3. Write `description`, or connect `shots` from H3 Shot (older), and write `soundscape`.
4. Connect `prompt` to the encode node and read `check` on the node.

## Settings that matter
- **mode**: t2va (text only), i2va (first frame), fl2va (first + last frame) or l2va (last frame). It decides the fixed first line.
- **length**: the clip in frames. It gives the duration of the instruction line and the one the cut times are checked against.
- **style**: the overall style, placed at the start of Shot 1.
- **description**: what is seen and heard, in order. Several shots: start a line with the second of the cut. Not used when `shots` is connected.
- **soundscape**: ambience and effects of the whole clip, 1 to 4 sentences. Do not leave it empty: H3 does not do silence.
- **music**: score the characters do not hear, or N/A.

## Outputs
- **prompt**: the finished prompt.
- **check**: the lint report. Shown on the node with the prompt.

## Tips
- Moving to H3 Prompt: `description` becomes `prompt`, `soundscape` becomes `sound`, and `mode` becomes `start from`.
