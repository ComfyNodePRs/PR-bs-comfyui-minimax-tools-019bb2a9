# BS H3 Label Map

Lists every declared reference with the slot it is wired to and the label to write in the prompt, and counts the labels. Connect it to the `refs` output of H3 MultiReference or H3 Reference to read the numbering before you write the prompt.

## How to use
1. Connect a `refs` output to `refs`.
2. Run the graph: the list appears on the node.
3. Write the prompt with the labels exactly as listed: `<Picture 1>`, `<Video 1>`, `<Audio 1>`.

## Outputs
- **label_map**: one line per reference, such as `ref_image_0 -> <Picture 1>  (appearance of <Subject 1>)`. Shown on the node.
- **pictures**: how many `<Picture>` labels exist.
- **videos**: how many `<Video>` labels exist.
- **audios**: how many `<Audio>` labels exist, the soundtracks of videos included.

## Tips
- Slots count from 0 (`ref_image_0`), labels from 1 (`<Picture 1>`).
- Pictures are numbered first, then videos. A video's own soundtrack takes the next `<Audio>` number, before the standalone audios.
- A warning appears when the references add up to more than 12 files, the most the hosted model accepts.
- H3 Prompt Lint counts the labels on its own when you connect `refs` to it.
