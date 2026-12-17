# BS H3 Image Parse Enhanced

Reads the answer of a prompt enhancer or a chat model and gives you a clean prompt and a canvas.
It sits between the chat model (or the enhancer) and H3 Image Encode.

## How to use
1. Connect the raw answer to **text**.
2. Set **megapixels** for the canvas.
3. Connect **prompt** to the prompt of H3 Image Encode.
4. For text to image, connect **width** and **height** to Encode too.
5. Read the info on the node.

## Settings that matter
- **megapixels**: used with the answer's aspect ratio to give the canvas. 16 is native for H3-Image.
- **fallback_aspect** (advanced): the ratio used when the answer carries none.

## Outputs
- **prompt**: the caption, taken out of its JSON, on one line.
- **aspect**: the ratio of the answer, or the fallback.
- **width**, **height**: the canvas on the 32 px grid.
- **info**: what was found, the caption length and the canvas.

## Tips
- It drops thinking blocks and code fences and takes expanded_caption from the JSON. Sending the raw JSON as the prompt is a common silent failure.
- When no JSON is found the text is used as it is, and the info says so.
- It stops with an error when the answer has no caption at all.
