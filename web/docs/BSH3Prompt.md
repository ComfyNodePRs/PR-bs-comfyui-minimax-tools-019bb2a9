# BS H3 Prompt

Write the shot in plain words and get the prompt MiniMax H3 expects. Without references it gives the three fields for text, first frame, first and last frame or last frame; with `refs` from H3 MultiReference, the six sections of a reference prompt. The prompt goes to MiniMax H3 Image To Video or to H3 Reference Encode.

## How to use
1. Connect `length` from H3 Plan, or type the clip's frames.
2. Write `prompt`: what is seen and heard, in order: the framing, who is there, what they do, how the camera moves.
3. Write `sound`, or leave it empty for the natural sound of the scene.
4. Without references, set `start from` to the frames you give the model. With references, connect `refs` and name them in the text: `<Subject 1>` is the person of `picture_1`.
5. Connect `prompt` to the encode node and read `check` on the node.

## Settings that matter
- **prompt**: a line that starts with the second of the cut opens a new shot, `3.5: a close-up of her hands`; a line that starts with "a" or "an" gets "the camera cuts to" in front. Spoken lines go in quotes after *says*, *asks*, *whispers*: each speaker gets a number. Quoted text nobody says (a sign) stays as written.
- **style**: the overall look, at the start of the first shot. `Live-action, cinematic` by default; empty = none.
- **start from**: text only, first frame, first and last frame, or last frame. It sets the fixed first line. Not used with references.
- **spoken language** (advanced): the tag of the spoken lines. `says in Spanish: "..."` in the text wins over it.
- **music** (advanced): score the characters do not hear, or N/A.
- **summary (with references)**, **extra subject lines (with references)**, **extra retention lines (with references)** (advanced): only with `refs`. An empty summary takes the opening of the prompt.

## Outputs
- **prompt**: the finished prompt.
- **check**: the lint report (format, labels, dialogue tags, shot times) and what the node did, such as the lines it tagged. Shown on the node with the prompt.

## Tips
- A text that already is a finished prompt passes through unchanged, checked.
- The first lines are the first shot: do not start the text with a timed line.
- `check` flags cuts past the end of the clip and shots shorter than about 1.2 s.
- `sound:`, `music:` and `style:` lines in the text are used only when that field of the node is empty (or N/A for music).
