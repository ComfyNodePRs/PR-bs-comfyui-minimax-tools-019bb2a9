# BS H3 MultiReference

Every reference of a Ref2VA shot on one node: up to 9 pictures, 3 videos, each with its soundtrack, and 3 audios. The sockets grow as you connect them and are numbered like the labels of the prompt. Its `refs` go to H3 Reference Encode, H3 Prompt or H3 Long Take Encode.

## How to use
1. Connect pictures to `picture_1`, `picture_2`...: `picture_1` is `<Picture 1>` in the prompt. A new socket appears each time you use one.
2. Connect videos, as 24 fps frames from H3 Conform Video, to `video_1`...; the sound of a video goes to the sound socket with the same number, `video_1_sound`.
3. Connect sounds on their own (a voice, music, effects) to `audio_1`...
4. Optionally write `describe`, one line per reference: `picture 1: a woman with short silver hair`, `picture 2: environment`, `audio 1: voice of Subject 1`.
5. Connect `refs` to H3 Reference Encode and read `label_map` on the node.

## Settings that matter
- **describe**: one line per reference, starting with its socket. After the colon: a role, a subject (`Subject 2`, or `motion of Subject 1`), a retention, and a short description, separated by commas. With nothing written, pictures are appearance, videos are the source video and audios are a voice timbre.
- Roles for pictures: appearance, first frame, last frame, keyframe, environment, object, style, look. Videos: source video, motion, performance, camera, structure, continuation source, appearance. Audios: voice timbre, exact speech, soundtrack, music, sound effects.
- **video_soundtrack** (advanced): for a video with its sound connected: reuse that sound as the final track (default), use it as a loose reference, or leave it out.

## Outputs
- **refs**: the references, for H3 Reference Encode, H3 Prompt, H3 Long Take Encode or H3 Prompt Lint.
- **label_map**: each socket, its label and what it is. Shown on the node; also the `label_map` input of H3 LLM Brief.

## Tips
- A described person or object becomes a subject: the first described picture is `<Subject 1>`, the next one `<Subject 2>`.
- A video's soundtrack takes an `<Audio>` number before the standalone audios: check `label_map` before writing the prompt.
- A video sound socket needs its video; for a sound on its own use `audio_1`.
- A `describe` line the node does not understand stops it with an example.
