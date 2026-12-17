# BS H3 Reference Encode

Encodes the prompt and every reference of a Ref2VA shot through ComfyUI's own MiniMax H3 Reference To Video, each reference in its slot. It takes `refs` from H3 MultiReference and gives the `positive` and the `latent` for sampling.

## How to use
1. Connect the text encoder to `clip`, the video VAE to `vae` and the audio VAE to `audio_vae`.
2. Connect `refs` from H3 MultiReference.
3. Set `width`, `height` and `length`, usually from H3 Plan.
4. Type the prompt on the node in plain words, naming the references by label: `<Subject 1> walks along a wet street and turns her head.` Or connect a text from H3 Prompt or H3 Task Prompt.
5. Run, read `info` on the node, then sample with `positive` and `latent`.

## Settings that matter
- **prompt**: plain words are laid out in the six sections for you. A line that starts with `sound:`, `music:` or `style:` sets that part. Several shots: start a line with the second of the cut, `3.5: a close-up of her hands`. Spoken lines: in quotes after *says*. A finished six-section prompt is used as written.
- **length**: frames at 24 fps on the 17k+5 grid (124 is about 5 s).
- **ref_image_size** (advanced): `match` scales the pictures to the generation's area; `max` keeps up to 2048 px on the short edge for the best identity, and is slower.
- **strict** (advanced): stop with an error when the prompt names a label that is not wired, instead of only reporting it.

## Outputs
- **positive**: the conditioning for the sampler.
- **latent**: the latent of the shot. For masked edits, use the one from NKD AV Latent instead.
- **label_map**: the slot and the label of every reference. Shown on the node.
- **info**: the check of the prompt against the wiring and, when the node laid out your text, the prompt sent to the model. Shown on the node.

## Tips
- A label that points at nothing is the most common silent failure: read `info` before sampling.
- When the text names no reference, `info` warns you: write `<Subject 1>` where the person appears.
- Without `vae` the pictures and videos only reach the text encoder; without `audio_vae` an audio only takes its label.
- Spoken lines are tagged English unless you name the language: `says in Spanish: "..."`.
