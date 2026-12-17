# BS H3 Image Label Map

Lists every reference picture of a chain with its input slot and the <Picture> and <Subject> labels to write in the prompt.
Put it after H3 Image MultiReference or H3 Image Reference when you want the list on its own node.

## How to use
1. Connect **refs** from H3 Image MultiReference or the last H3 Image Reference.
2. Run the workflow and read the list on the node.
3. Write the prompt with those labels, or check the one you have against them.

## Settings that matter
- **refs**: the only input. Nothing to set.

## Outputs
- **label_map**: one line per picture: its slot (image_1 is picture_1), its <Picture N> label, its <Subject N> label, its role and relation, and its description.
- **pictures**: how many pictures are declared. Type it as **pictures** on H3 Image Prompt Lint.

## Tips
- <Picture 1> is always the picture being edited.
- A second Subject taken from the same picture shows "(same picture)" as its slot: it shares the <Picture> label of the line above.
