# BS Drama 3 Script

Writes the text for Fish Audio Drama 3 with its direction tags, so you do not have to remember them. Its `text` goes to the text of Drama 3 Generate, from the ComfyUI-Drama3 pack.

## How to use
1. Set `lines` to how many lines the script has: the node shows the fields of each line.
2. Type the words of each line in `line 1`, `line 2`...
3. Set `line 1: speaker`: speaker 0 uses the voice wired to `voice0` of Drama 3 Generate, speaker 1 uses `voice1`.
4. Choose `line 1: delivery`, or type a short direction in `line 1: delivery in your own words`. Add `line 1: sound before it` if the line needs one.
5. Connect `text` to Drama 3 Generate and read `check` on the node.

## Settings that matter
- **line N**: the words. A sound goes where it happens: `Well [sighs] fine, you win.` Only some words: `<whisper>...</whisper>`, `<slow>...</slow>`, `<emphasis>...</emphasis>`.
- **line N: delivery**: how the whole line is played (excited, sad, whispering, icy calm...), written in square brackets before it. `plain, as the voice clip` writes nothing.
- **line N: delivery in your own words**: any short direction in plain words; it takes the place of the menu.
- **line N: sound before it**: a pause, a sigh, a laugh and others before the line.
- **language**: optional hint of the main language, written after each line and never spoken. Each line is still spoken in the language it is written in.

## Outputs
- **text**: the script, one line per take, each opened by its speaker tag. Shown on the node.
- **check**: how many lines, about how many seconds of speech, which voices to wire, and anything the model would misread. Shown on the node.

## Tips
- Text in round parentheses is read aloud: directions go in square brackets.
- Keep each direction short, on one line, with no brackets inside brackets.
- The voice clip sets the base: for a strong emotion, clone from a clip that already has some. Keep `top_k` at 0 in Drama 3 Generate.
- Now and then a take comes out empty and its line is missing: change the seed and run again.
