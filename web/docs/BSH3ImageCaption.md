# BS H3 Image Caption

Writes a text-to-image caption for H3-Image from one field per thing, in the order of the official guide.
Its prompt goes to the prompt of H3 Image Encode. You can also type the caption straight on Encode; this node is for when you prefer separate fields.

## How to use
1. Write the **subject**: who or what, and what they are doing. It is the only field that cannot stay empty.
2. Fill the fields you need: **setting**, **composition**, **lighting**, **style**.
3. Add any lettering in **texts**, one line per text.
4. Connect **prompt** to the prompt of H3 Image Encode.
5. Read the check on the node.

## Settings that matter
- **style preset**: a ready look for the whole picture (1950s colour film noir, 16mm documentary, oil painting...), written as what can be seen: grain, halation, contrast, the colour of the film, the softness of old lenses. It goes last in the prompt. **style, in your words** (advanced) adds your own words to it, or works alone with the preset on none.
- **composition**: shot size, camera height, where each thing sits in the frame.
- **style**: the medium, named by what is visible, e.g. "a 35mm colour photograph with natural grain".
- **texts**: one line per text: TEXT | where | how it is set | what it is. Example: OPEN LATE | across the top | bold condensed capitals | headline.
- **palette**, **extra** (advanced): dominant colours, and anything else as full sentences.
- **no_text** (advanced): on adds a sentence that keeps lettering out of the picture. Ignored when texts are given.

## Outputs
- **prompt**: the caption, one paragraph.
- **check**: the prompt check, with its length.

## Tips
- Use it with the prompt enhancer off.
- H3-Image was trained on long, concrete captions: the check notes a short one. Write what is visible, not moods.
- Text that must appear goes in straight double quotes; the node writes them for you.
