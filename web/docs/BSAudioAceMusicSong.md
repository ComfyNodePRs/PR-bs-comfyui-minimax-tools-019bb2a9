# BS ACE Music Song

Writes a song for ACE Music V1 Flash: the description of the sound, the lyrics with their section tags, and the plan that fixes tempo, key, metre and language. Its outputs go to `caption`, `lyrics`, `plan` and `duration` of ComfyUI's ACE Music Flash nodes.

## How to use
1. Describe the music in `genre and style`, as specifically as you can.
2. Choose `voice`, or describe it in `voice in your own words`. Fill `instruments`, `mood` and `production`.
3. Set `seconds`, and `tempo (BPM)`, `key`, `metre` and `language` if you want them fixed.
4. Set `sections`. For each one choose its tag in `section 1`, add notes in `section 1: arrangement` and type the lines in `section 1: words`.
5. Connect the outputs to the ACE Music Flash nodes and read `check` on the node.

## Settings that matter
- **genre and style**: weighs most. Describe the sound rather than naming an artist.
- **voice**: who sings. `instrumental, no voice` gives a track without words, whatever the sections say. With `your own words`, only `voice in your own words` describes the voice.
- **seconds**: the longest the song may run, up to 600 s. The model may end a little earlier.
- **tempo (BPM)**: 0 leaves the tempo to the model; any other value is fixed in the plan.
- **key**, **metre**: fixed in the plan unless left to the model.
- **language**: choose it whenever tempo, key or metre is fixed: a plan without a language is sung as English.
- **sections**: `none: instrumental` gives no lyrics. A section with no words is an instrumental passage.

## Outputs
- **caption**: the description of the sound.
- **lyrics**: the sections with their tags; arrangement notes go inside the tag, after a dash.
- **plan**: the fixed lines (bpm, keyscale, language, timesignature); empty when nothing is fixed.
- **duration**: the seconds, for the duration input.
- **check**: what is fixed, the characters used and the warnings. Shown on the node with the caption, lyrics and plan.

## Tips
- One sung phrase per line. Backing voices go in parentheses and are sung: `(oh yeah)`.
- The model sings what is written: write the chorus again where it returns.
- Description and lyrics together hold 4,096 characters; `check` also warns when there are too many lines for the duration.
- Each seed is another song for the same words.
