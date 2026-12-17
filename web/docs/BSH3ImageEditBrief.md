# BS H3 Image Edit Brief

Writes the three-part edit paragraph of H3-Image from the reference chain: what each picture is, what the target image shows and how each Subject reaches it, then what changes.
It sits between H3 Image MultiReference and the prompt of H3 Image Encode.

## How to use
1. Connect **refs** from H3 Image MultiReference.
2. Read its label map to know the <Subject> labels.
3. In **the target image...** finish the sentence, e.g. "shows <Subject 1> wearing <Subject 2>".
4. In **what changes** write only what is new or changed, as full sentences.
5. Connect **prompt** to the prompt of H3 Image Encode, and read the check on the node.

## Settings that matter
- **style preset**: a ready look for the whole picture (1950s colour film noir, 16mm documentary, oil painting...), written as what can be seen: grain, halation, contrast, the colour of the film, the softness of old lenses. It goes last in the prompt. **style, in your words** (advanced) adds your own words to it, or works alone with the preset on none.
- **the target image...** (overview): completes "The target image ...". Use the Subject labels from the label map. It cannot stay empty.
- **what changes** (details): optional. Only the new or changed parts; literal text in single quotes.
- **extra_definitions** (advanced): more "The ... in <Picture N> is <Subject M>." sentences.
- **extra_relations** (advanced): more relationship sentences.

## Outputs
- **prompt**: one paragraph: the definitions, the target image sentence with one relationship per Subject, then the changes.
- **check**: the prompt check against the pictures of the chain.
- **label_map**: the labels of the chain.

## Tips
- Use it with the prompt enhancer off.
- Only described pictures are Subjects. In MultiReference a picture after the first with no line of its own gets no Subject: give it a line.
- Never describe a fully preserved Subject again: use its bare label as an anchor ("beside <Subject 2>").
