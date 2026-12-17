# BS H3 Image Prompt Lint

Checks an H3-Image prompt before you spend GPU time. The prompt passes through unchanged, so you can put the node just before H3 Image Encode.

## How to use
1. Type the **prompt** on the node, or connect a text.
2. Set **pictures** to how many pictures are wired. H3 Image Label Map counts them.
3. Choose the **family**, and set **width** and **height** for p-h3-image.
4. Run and read the check on the node.
5. Connect the **prompt** output on to H3 Image Encode if you like.

## Settings that matter
- **pictures**: -1 = unknown: labels are only checked for gaps. With a number, a label beyond it is an error.
- **family**: h3-image or p-h3-image.
- **width** / **height**: with p-h3-image, the check compares the ratio written in the request with the canvas.

## Outputs
- **check**: "OK: no blocking problems" or the number of errors, then one line per finding: ERROR, warn or info.
- **ok**: false when there is an error.
- **prompt**: the prompt, unchanged.

## Tips
- It catches labels that point at nothing, wired pictures never named, the enhancer's raw JSON sent as the prompt, <Video> or <Audio> labels, and a prompt long enough to be cut off.
- For an edit brief it also checks that every Subject is defined and has exactly one relationship, and that the paragraph has no line breaks.
