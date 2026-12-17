# BS H3 Prompt Lint

Checks any MiniMax H3 prompt, hand-written, generated or written by an LLM, before you spend GPU time. Put it between the prompt and the encode node: the prompt comes out unchanged, with a report.

## How to use
1. Type a finished prompt on the node, or connect a text to `prompt`.
2. Connect `refs` from H3 MultiReference so the labels are counted from the wiring.
3. Set `length` to the clip's frames so the times are checked.
4. Connect the `prompt` output to the encode node and read `check` on the node.

## Settings that matter
- **length**: the clip in frames; 0 = unknown, no time checks.
- **pictures**, **videos**, **audios** (advanced): how many labels of each kind are wired, when `refs` is not connected. -1 = unknown. Ignored when `refs` is connected.
- **strict** (advanced): stop the workflow when there are errors.

## Outputs
- **prompt**: the same text, unchanged.
- **check**: errors, warnings and notes. Sections present and in order, labels that exist in the wiring, subjects defined, dialogue tags closed and tagged with a language, shot numbers and cut times inside the clip, retention markers, negations, empty soundscape. Shown on the node.
- **ok**: true when there are no errors.

## Tips
- Without `strict`, errors stop nothing: read `check`.
- Run the answer of an LLM (from H3 LLM Brief) through this node before encoding.
- "Connected but never named" is a warning: a wired reference the prompt never mentions.
- Negations tend to backfire: describe what is there instead.
