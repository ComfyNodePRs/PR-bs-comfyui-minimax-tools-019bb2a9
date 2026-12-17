# BS H3 Reference Prompt (older)

Builds the six-section Ref2VA prompt from the declared references. It is kept so older workflows load; for new work use H3 Prompt with `refs` connected, or type the prompt on H3 Reference Encode. This node writes subject_definitions, the summary with its task-type prefix, a retention_analysis line per reference, detailed_description, overall_soundscape and non_diegetic_music; you write the summary and the shots.

## How to use
1. Connect `refs` from H3 MultiReference or H3 Reference.
2. Connect `length` from H3 Plan.
3. Write `summary`: 2 to 4 sentences on what happens and what each reference is for.
4. Write `description` with `<Subject N>` and the labels of the label map, or connect `shots` from H3 Shot (older). Then write `soundscape`.
5. Connect `prompt` to H3 Reference Encode and read `check` on the node.

## Settings that matter
- **summary**: the [task type] prefix is added for you. Left empty, `check` warns.
- **style**: optional style sentence that opens detailed_description.
- **description**: what is seen and heard. Several shots: start a line with the second of the cut. Not used when `shots` is connected.
- **task_types** (advanced): `auto` derives them from the roles. Or write them joined by "+": `video editing + reference generation + audio reuse`.
- **extra_definitions**, **extra_retention** (advanced): extra lines for subject_definitions and retention_analysis.

## Outputs
- **prompt**: the six-section prompt.
- **label_map**: the slot and the label of every reference.
- **check**: the lint report, counted against the wiring. Shown on the node with the prompt.

## Tips
- An unknown task type stops the node. The valid ones: video editing, video continuation, keyframe completion, reference generation, audio reference, audio reuse.
