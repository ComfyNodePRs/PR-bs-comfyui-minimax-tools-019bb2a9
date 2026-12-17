# BS H3 Task Prompt (older)

A finished prompt for a production task, with the same blanks for every task. It is kept so older workflows load; for new work use H3 Task Prompt, which shows only the fields of the task you choose. The prompt goes to the encode node, and `wiring` says how to wire the task.

## How to use
1. Choose the `task`: character swap, head swap, background swap, restyle, dubbing, foley and more.
2. Connect `length` from H3 Plan.
3. Fill `subject` (who or what the task acts on), `target` (what it becomes, what is added, the new look or place) and `detail` (placement or setting).
4. Read `wiring` on the node: which media goes where and which route the task uses. Wire your references that way.
5. Connect `prompt` to the encode node and read `check`.

## Settings that matter
- **subject**: empty writes a neutral placeholder. **target**: leave it empty to see the example.
- **scene**: your own full shot description. It replaces the preset's shot text; the fixed sections stay.
- **dialogue**, **language**: the words spoken, for the tasks that speak. **voice** (advanced) adds a tone, "in a low, steady voice".
- **source_has_audio**: on when the source video comes with its soundtrack wired.
- **use_image**: for tasks where the picture is optional (style, look, background, object): include it.
- **soundscape**: empty = the preset's ambience line. **music** (advanced): the score, or N/A.

## Outputs
- **prompt**: the finished prompt, its labels numbered for the wiring of the task.
- **wiring**: the route (references, masked AV latent or base prompt), the wiring step by step and tips. Shown on the node.
- **check**: the lint report. Shown on the node.

## Tips
- The labels follow the wiring the task expects: wire the references in the order `wiring` lists, or the labels point at the wrong media.
