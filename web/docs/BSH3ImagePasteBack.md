# BS H3 Image Paste Back

Puts an edited crop back where H3 Image Crop Region took it from, with a feathered edge.
Everything outside the region is the original, untouched: the answer to edits that drift when the whole frame is redrawn.

## How to use
1. Connect the original picture, the one the crop was cut from, to **image**.
2. Connect the edited crop to **crop**, best through H3 Image Register Crop.
3. Connect **region** from H3 Image Crop Region.
4. Optionally connect a **mask** to paste only part of the crop.
5. Save or carry on with the **image** output.

## Settings that matter
- **feather**: width in pixels of the blend at the region's edges. Default 32. Edges that touch the picture's border are not feathered.
- **mask**: optional. Either the picture's mask (the soft_mask of H3 Image Inpaint Mask) or the crop's own mask at its working size (the crop_mask of H3 Image Crop Region). The feather softens it too.

## Outputs
- **image**: the original picture with the edited region in place.

## Tips
- The crop can come back at any size: it is scaled back to the region.
- The picture must be the same size as the one the region was cut from, or the node stops.
- Check the edge of the zone at full size: a line that breaks or doubles there needs H3 Image Register Crop before this node.
