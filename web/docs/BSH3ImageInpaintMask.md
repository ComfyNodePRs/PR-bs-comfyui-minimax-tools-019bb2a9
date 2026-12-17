# BS H3 Image Inpaint Mask

Prepares a painted mask for inpainting with H3-Image: grown and snapped outwards to the 16 px latent grid, plus a soft version to put the result back over the original.

## How to use
1. Paint the area to repaint and connect it to **mask**.
2. Set **grow** and **feather**; the defaults suit most cases.
3. VAE Encode the prepared picture, then Set Latent Noise Mask with **latent_mask**, and sample from that latent instead of the one from H3 Image Encode.
4. Use **soft_mask** to composite the decoded result over the original, for example as the mask of H3 Image Paste Back.
5. Read the info on the node: the size and place of the repaint area.

## Settings that matter
- **grow**: pixels added around the painted area. Default 16.
- **feather**: softness of the compositing mask. Default 16.
- **snap** (advanced): the latent cell size. H3-Image's is 16 px: leave it.

## Outputs
- **latent_mask**: hard mask on the 16 px grid, for Set Latent Noise Mask.
- **soft_mask**: feathered mask, to composite the pixels.
- **info**: the repaint area, or a note that the mask is empty.

## Tips
- Pixels outside the mask still pass through the VAE: composite the result over the original so they stay untouched.
- In the prompt, describe what the area contains when finished, not what was there.
