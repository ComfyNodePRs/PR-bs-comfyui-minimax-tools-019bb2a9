# BS H3 LLM Brief

Prepares the instructions for any LLM node, local or API, to write or expand a MiniMax H3 prompt in the official grammar: the rules, the clip duration, the labels it may use and the exact first line. It feeds an LLM node; the answer goes through H3 Prompt Lint before encoding.

## How to use
1. Choose `format`: `ref (six sections)` for Ref2VA, or t2va, i2va, fl2va, l2va.
2. Write `request`: what you want, in any language, in your own words.
3. Connect `length` from H3 Plan.
4. For Ref2VA, connect `label_map` from H3 MultiReference. To keep and expand a prompt you already have, connect it to `draft`.
5. Connect `system_prompt` and `user_message` to the matching inputs of your LLM node.
6. Run the LLM's answer through H3 Prompt Lint, then to the encode node.

## Settings that matter
- **format**: which rules the LLM gets. For i2va, fl2va and l2va the exact instruction line is given, to be copied as line 1.
- **length**: the clip duration; every time the LLM writes must fall inside it.
- **shots**: the planned number of shots. It sets the shot index of the FL2VA / L2VA instruction line.
- **label_map**: the only labels the LLM may use. Read with `ref (six sections)` only.
- **draft**: a prompt, e.g. from H3 Prompt or H3 Task Prompt, whose labels, sections and dialogue the LLM keeps.

## Outputs
- **system_prompt**: the rules of the grammar.
- **user_message**: the request, the duration, the labels, the instruction line and the draft.

## Tips
- The LLM is told to write in English and to keep dialogue and on-screen text in their own language.
- This node shows no text on itself: preview its outputs to read them.
