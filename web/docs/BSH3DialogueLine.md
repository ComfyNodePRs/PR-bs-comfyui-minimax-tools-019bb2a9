# BS H3 Dialogue Line (older)

One spoken line written the way MiniMax H3 expects it. It is kept so older workflows load; for new work use H3 Prompt, where a line in quotes after *says* is tagged for you. This node puts speaker, id and tone outside the tags and only the language tag and the words inside `<d>...</d>`, and feeds the `dialogue` input of H3 Shot (older).

## How to use
1. Write who speaks in `speaker`, with the voice, or a label such as `<Subject 1>`.
2. Set `speaker_id`: 1 writes (S1). Keep the same id for the same speaker across the whole prompt.
3. Type the exact words in `text`, in their own language, with no tags.
4. To chain several lines in one shot, connect `dialogue` to `previous` of the next H3 Dialogue Line.
5. Connect the last `dialogue` to the `dialogue` input of H3 Shot (older).

## Settings that matter
- **language**: the language tag of the line.
- **delivery**: `on screen`, or `off-screen voiceover`, which uses the official phrase and states that the lips stay closed.
- **action**: optional action before speaking, "places a loaf on the counter".
- **tone**: optional tone after "says", "in a low, steady voice".

## Outputs
- **dialogue**: this line, after the earlier ones from `previous`. Shown on the node.

## Tips
- Write only the words in `text`: the tags are added for you.
- Moving to H3 Prompt: write `The baker says: "Good morning."` in its text and set `spoken language`.
