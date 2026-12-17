# BS H3 Conform Audio

Fits a recording to a MiniMax H3 clip. With length 0 it tells you the clip
length the recording needs; with a length it pads or trims the audio to
that clip. It sits between the audio loader and the generation node.

## How to use
1. Connect the recording to **audio**.
2. For an exact-voice shot leave **length** at 0: the clip is sized for
   the audio.
3. Add about 0.5 s of **lead_silence** before the first syllable.
4. Wire the **length** output to the length of the generation node,
   and **audio** to its audio input.
5. To fit the audio to a clip you already have, type its frame count in
   **length** instead.

## Settings that matter
- **length**: 0 sizes the clip for the audio (rounded up to 17k+5).
  Any other value is moved up to 17k+5 and the audio is padded or cut to it.
- **lead_silence**: seconds of silence before the audio. About 0.5 s
  helps lip sync start cleanly.
- **tail_silence**: seconds of silence after the audio, only when the
  clip is sized for it. Speech that ends inside the last 17 frames
  degrades, so leave some room.
- **fade_out_ms** (advanced): the fade when the audio has to be cut.

## Outputs
- **audio**: the fitted audio.
- **length**: the clip length in frames.
- **seconds**: that length in seconds.
- **duration_text**: the S.SS duration for the prompt.
- **info**: what was added or cut.

## Tips
- Exact-voice shots are sized by the audio, not the other way round.
- Read **info**: it warns when audio was cut from the end and when the
  clip is above the trained range (362 frames).
