# BS H3 Image LLM Brief

Gives you the system prompt and the message for any chat model, so that it writes an H3-Image caption, edit brief or short instruction in the right grammar.
It feeds a chat model node (ComfyUI's Generate Text or an API node); H3 Image Parse Enhanced reads the answer back.

## How to use
1. Choose the **mode**.
2. Write the **request** in your own words, in any language.
3. For an edit, connect **label_map** from H3 Image MultiReference and give the chat model the same pictures, in the same order.
4. Connect **system_prompt** and **user_message** to the chat model.
5. Send the model's answer to H3 Image Parse Enhanced.

## Settings that matter
- **style preset**: a ready look for the whole picture (1950s colour film noir, 16mm documentary, oil painting...), written as what can be seen: grain, halation, contrast, the colour of the film, the softness of old lenses. It goes last in the prompt. **style, in your words** (advanced) adds your own words to it, or works alone with the preset on none.
- **mode**: text to image (a caption and a ratio), edit brief (the three-part edit paragraph and a ratio) or edit instruction (one short sentence).
- **aspect**: fixes the ratio. Empty lets the model choose.
- **draft**: optional, a prompt to improve instead of starting from the request alone.
- **label_map**: tells the model which pictures and Subjects exist. Not used in text to image.

## Outputs
- **system_prompt**: the rules for the chat model.
- **user_message**: your request, with the labels and the ratio.

## Tips
- Text to image and edit brief answer in JSON: always pass the answer through H3 Image Parse Enhanced, never straight to Encode.
- Edit instruction answers with the instruction only: use it as the prompt without the enhancer, for example with an adapter trained on short instructions.
