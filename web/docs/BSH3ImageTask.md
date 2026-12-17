# BS H3 Image Task Prompt

The finished prompt of a still-image task. Choose the task and the node shows only the fields that task asks for, each under its own name. It feeds the prompt of H3 Image Encode; its references come from H3 Image MultiReference.

## How to use
1. Choose the **task**. The box **references of this task** says at once how many pictures it takes, which socket each one goes into, and which field describes it.
2. Connect the pictures to **H3 Image MultiReference** in that order: picture_1 is <Picture 1>, picture_2 is <Picture 2>.
3. Fill in the fields. A field whose name ends in "· picture_1" describes what that picture shows, in a few words, the way you see it: "man with the grey beard and the green wool coat".
4. Connect **prompt** to H3 Image Encode and run. Read **check** and **wiring** on the node.

## Settings that matter
- **style preset**: a ready look for the whole picture (1950s colour film noir, 16mm documentary, oil painting...), written as what can be seen: grain, halation, contrast, the colour of the film, the softness of old lenses. It goes last in the prompt. **style, in your words** (advanced) adds your own words to it, or works alone with the preset on none.
- **task**: what the picture is for. With one picture of a person and the place in words, use "character in a new scene". With a photo of the place as well, use "character in a photographed place".
- A field left empty writes the example shown in grey: fine for a first try, never for the real shot.

## Outputs
- **prompt**: the finished prompt, for H3 Image Encode with the prompt enhancer off.
- **wiring**: which picture goes into which socket, the canvas size, the sampling and the task's tips.
- **check**: problems the prompt still has. "OK" means none blocks it.
- **short instruction**: the same task in one sentence, for the prompt enhancer or an adapter trained on short instructions.

## Tips
- The order of the pictures is the order of the labels: a picture in the wrong socket gives the wrong person the wrong role.
- Describe a person by what is visible (hair, beard, clothes), not by a name.
- The panel below shows the help of the task chosen on the node.
