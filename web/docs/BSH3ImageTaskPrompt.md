# BS H3 Image Task Prompt (older)

The older form of H3 Image Task Prompt, with the same blank fields for every task. It is kept so that older workflows load and run as before: for new work use H3 Image Task Prompt, which shows only the fields of the task you choose.
It writes a ready prompt for a still-image task, with its wiring, for the prompt of H3 Image Encode.

## How to use
1. Choose the **task**: replace, add, remove, relight, restyle, outfit, character sheet, storyboard, first and last frame for video and more.
2. Choose the **form**: brief or instruction.
3. Fill the fields the task needs. An empty field takes the task's own example.
4. Connect **prompt** to the prompt of H3 Image Encode.
5. Read the wiring on the node and connect the pictures as it says.

## Settings that matter
- **style preset**: a ready look for the whole picture (1950s colour film noir, 16mm documentary, oil painting...), written as what can be seen: grain, halation, contrast, the colour of the film, the softness of old lenses. It goes last in the prompt. **style, in your words** (advanced) adds your own words to it, or works alone with the preset on none.
- **form**: brief is the finished prompt for the model, enhancer off. instruction is one short sentence, for the prompt enhancer or an adapter trained on short instructions.
- **subject**: who or what the task acts on.
- **target**: what it becomes, what is added, the new place or look.
- **detail**: placement, action, how it is worn. For a storyboard, one panel per line.
- **texts**: text that must appear, one per line: TEXT | where | how it is set | what it is.

## Outputs
- **prompt**: the prompt in the chosen form.
- **wiring**: which picture goes into which slot (picture_1 is <Picture 1>), the canvas, the sampling, the seed and the enhancer setting.
- **check**: the prompt check.
- **brief**, **instruction**: both forms, whatever form is set.

## Tips
- Every edit redraws the whole frame: put all the changes in one pass, or work on a crop and paste it back.
