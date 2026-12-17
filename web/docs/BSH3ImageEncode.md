# BS H3 Image Encode

Encodes an H3-Image prompt with its reference pictures and wires each picture into its slot.
It sits between the prompt and references and the sampler: it returns the model, the positive, the zeroed negative and the empty latent.

## How to use
1. Connect **clip** (CLIPLoader, type minimax) and **vae** (the image VAE).
2. For an edit connect **refs** from H3 Image MultiReference. Leave it empty for text to image.
3. Connect **width** and **height** from H3 Image Prepare (edit) or H3 Image Plan (text to image).
4. Type the **prompt** on the node, or connect a text from H3 Image Task Prompt, Edit Brief or Caption.
5. Send **positive**, **negative** and **latent** to the sampler, and sample with the **model** output.
6. Read the info on the node before you judge the result.

## Settings that matter
- **family**: h3-image, or p-h3-image for the distilled model.
- **backend**: core uses ComfyUI's own conditioning node. KJ Prompt Weight uses KJNodes' MiniMax H3 Prompt Weight, which also reads (word:1.3) weights and [a|b] blends. Connect **model** for it; h3-image only.
- **width** / **height**: 0 and 0 = the first picture's size, or the model's default without pictures.
- **strict** (advanced): stop with an error when the prompt names a picture that is not wired.
- **weight_strength** (advanced): KJ Prompt Weight only, a multiplier on the weights in the prompt.
- **empty_image_until** (advanced): KJ Prompt Weight, text to image only. Softens the hard text-to-image look; 0.25 is the first two of six steps.

## Outputs
- **model**: patched by KJ Prompt Weight, or passed through untouched with core.
- **positive**, **negative**: the negative is zeroed, as these distilled models expect.
- **latent**: the empty latent at the canvas size.
- **label_map**, **info**: the labels, the prompt check, the tokens each picture weighs and the sampling recipe.

## Tips
- Sampling with RES4LYF: sigmas 1.0, 0.977, 0.897, 0.746, 0.520, 0.240, 0.0 from NKD Sigmas Curve; ClownsharKSampler linear/euler, eta 0.85, 2 steps, CFG 0.7 (up to 0.85 for more stability); ClownsharkChainsampler linear/euler, eta 1, CFG 1, the rest, with ClownOptions Sigma Scaling s_noise 0.95.
- The official template also works: KSampler, 6 steps, CFG 1, euler + simple.
- Without vae the pictures only reach the text encoder and are not anchored as reference latents.
- Fix every "ERROR" line of the info before you sample: a label that points at nothing, or an enhancer's raw JSON sent as the prompt.
