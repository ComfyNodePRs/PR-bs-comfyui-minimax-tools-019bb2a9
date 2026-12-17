# BS H3 Shot (older)

One shot of a multi-shot clip. It is kept so older workflows load; for new work use H3 Prompt, where a line that starts with the second of the cut opens a new shot. This node writes the shot numbers, the "At MM:SS.mmm" cut times and the camera sentence, and feeds the `shots` input of H3 Base Prompt (older) or H3 Reference Prompt (older).

## How to use
1. Write the shot in `description`: framing, subject, 2 to 4 actions, sounds.
2. For every shot after the first, set `cut_time` to the second it starts.
3. Chain: connect `shots` to the `shots` input of the next H3 Shot.
4. Connect the last `shots` to H3 Base Prompt (older) or H3 Reference Prompt (older).

## Settings that matter
- **cut_time**: the second at which this shot starts. Ignored for the first shot of the chain.
- **cut_phrase** (advanced): the words placed after the cut time. With the default "the camera cuts to", write the description as "a close-up of ...". "(already in the description)" adds nothing.
- **camera**, **amplitude**, **speed**: a camera move in the official form (move, amplitude, speed). `none` writes no camera sentence.
- **camera_target**: optional end of the camera sentence, "toward the folded letter in her hands".
- **dialogue**: lines from H3 Dialogue Line (older), added at the end of the shot.

## Outputs
- **shots**: the chain of shots.
- **preview**: the shots as they will be written. Shown on the node.

## Tips
- An empty description stops the node.
- H3 Prompt has no `shots` input: this node only feeds the older prompt nodes.
