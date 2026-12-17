# BS H3 Task Prompt

The finished prompt of a video production task: character swap, background swap, dubbing, restyle, face refine and more. Choose the task and the node shows only the fields that task asks for, each under its own name. Its references come from H3 MultiReference.

## How to use
1. Choose the **task**. The box **references of this task** says at once how many references it takes, which socket of H3 MultiReference each one goes into (picture_1, video_1, audio_1) and which field describes it.
2. Connect the references to H3 MultiReference in those sockets. Tasks marked "(masked)" work on the source video through a mask instead.
3. Fill in the fields. A field whose name ends in "· picture_1" or "· video_1" describes what that reference shows, in a few words.
4. Set **length** to the shot's frames and connect **prompt** to the encoder. Run and read **check** and **wiring** on the node.

## Settings that matter
- **task**: the production job. The fields below it change with it.
- **length**: frames of the clip; it moves to the 17-frame grid of H3.
- **sound**: ambience and effects of the whole clip. Empty uses the task's ambience line.
- **your own shot description**: optional. Your words replace the shot text the task writes; the fixed sections stay.
- **style**: the overall look in a few words.

## Outputs
- **prompt**: the finished prompt.
- **wiring**: step by step, which picture, video and sound goes into which socket, and the route the task needs.
- **check**: problems the prompt still has.

## Tips
- A field left empty writes the example shown in grey: fine for a first try, never for the real shot.
- State the pace and the camera speed in the action: soft words alone can give slow motion.
- The panel below shows the help of the task chosen on the node.
