# BS H3 Long Take Encode

The prompt of a video longer than the model samples at once (30 seconds, a minute), for ComfyUI's MiniMax H3 Context Windows. You write the whole take once, by seconds; each window is told only the part that happens while it runs, with the references of `refs`.

## How to use
1. Connect `clip`, `vae` and `audio_vae`. Connect `refs` from H3 MultiReference, or leave it empty to make the take from the text alone.
2. Set `width`, `height` and `length` for the whole video (719 = 30 s, 1450 = 60 s).
3. Set `window` as long as the machine allows at this size, and `overlap`.
4. Write the take in `prompt`: first what every window is told, then lines that start with a second, `8: The camera rises above the boat.`
5. Wire `context_length` and `context_overlap` into MiniMax H3 Context Windows and turn on its `split_conds_to_windows` (under its advanced inputs).
6. Sample with `positive` and `latent`, and read `info` on the node.

## Settings that matter
- **length**, **window**, **overlap**: frames on the 17k+5 grid; 719, 209 and 39 by default. A longer window means fewer joins.
- **prompt**: what comes before the first timed line goes to every window: who is there, where, and that it is one continuous shot. A timed line runs until the next one. `sound:`, `music:` and `style:` lines work as in any prompt.
- **ref_image_size**, **strict** (advanced): as on H3 Reference Encode.

## Outputs
- **positive**: one conditioning per window, in the order Context Windows reads them.
- **latent**: the latent of the whole video.
- **context_length**, **context_overlap**: the window and the overlap in frames, for MiniMax H3 Context Windows.
- **info**: the windows, where they join, the prompt each one got and its check. Shown on the node.

## Tips
- Write short beats, three to five seconds each, and say what goes on in each: a beat that lasts across two windows is told to both.
- Keep spoken lines away from the joins `info` lists.
- When the last window is bunched up, `info` names even layouts nearby (30 s: 4 x 209 with 39 of overlap).
- `split_conds_to_windows` is what gives each window its own prompt: without it, every window gets the same.
