# BS H3 Reference

Declares one reference of a Ref2VA shot (a picture, a video or an audio) and what it is for, with every setting as a widget. Chain several through `refs`; the chain goes to H3 Reference Encode or H3 Prompt. H3 MultiReference does the same for most shots on one node: use this one when its text does not cover your case.

## How to use
1. Connect one medium: `image`, `video` or `audio`. A video can also take its own soundtrack on `audio`.
2. Choose the `role`, or leave `auto` (appearance for a picture, source video for a video, voice timbre for an audio).
3. To bind it to a person or a thing, set `subject` to a number and write `subject_description` once for that subject.
4. For the next reference, add another H3 Reference and connect this node's `refs` output to its `refs` input.
5. Connect the last `refs` to H3 Reference Encode.

## Settings that matter
- **role**: what the reference gives. It must fit the medium; a role that does not fit stops the node and lists the ones that do.
- **subject**: 0 = not a subject. The same number on several references (a face, a motion video, a voice) describes one `<Subject N>`.
- **subject_description**: short, e.g. "the elderly sailor with a grey beard".
- **retention**: how strictly it is kept; `auto` is usually right. Pictures and videos: fully_preserved, partially_preserved, attribute_transfer, weak_reference. Audio: fully_copy, partially_copy, reference, weak_reference.
- **note**: optional, what exactly is kept, in your words. It replaces the default text of its retention line.
- **video_soundtrack**: only for a video with an audio connected: reuse its sound 1:1 as the final track, use it as a loose reference, or do not send it.

## Outputs
- **refs**: the chain so far, for the next H3 Reference, H3 Reference Encode, H3 Prompt, H3 Long Take Encode or H3 Prompt Lint.
- **label_map**: the slot and the label (`<Picture 1>`, `<Video 1>`, `<Audio 1>`) of every reference in the chain. Shown on the node.

## Tips
- Connect a picture or a video, not both, and never an audio with a picture: use a second node.
- A batch of pictures on `image` adds one `<Picture>` per image, all with the same role and subject.
- Videos are frames at 24 fps: run them through H3 Conform Video first.
- The model takes up to 9 pictures, 3 videos and 3 standalone audios.
