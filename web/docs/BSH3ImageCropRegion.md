# BS H3 Image Crop Region

Cuts the area you want to work on out of a large picture, with context around it, and scales it to a working size on the 32 px grid.
Edit the crop with H3-Image, then H3 Image Register Crop and H3 Image Paste Back put it back: the rest of the picture stays pixel-exact.

## How to use
1. Connect the large picture to **image**.
2. Mark the area: paint a **mask**, or type the box in **x**, **y**, **width**, **height**.
3. Set **megapixels**, the size the crop is worked at.
4. Send **crop** to picture_1 of H3 Image MultiReference, and the **width** and **height** outputs to H3 Image Encode.
5. Keep **region** and **crop** for H3 Image Register Crop and H3 Image Paste Back.

## Settings that matter
- **x**, **y**, **width**, **height**: the box in pixels. Ignored when a mask is connected: the box is then the mask's own.
- **pad**: how much surrounding picture comes along, as a factor of the box. Context makes the edit blend. Default 1.25.
- **aspect**: free, or a ratio the region is grown to.
- **megapixels**: 0 = the crop's own pixels. Larger than the crop gives the model more room for detail; for H3-Image work at 8 MP or more.

## Outputs
- **crop**: the region, enlarged or reduced to the working size with Lanczos.
- **crop_mask**: the mask cut to the region at the working size; all white without a mask.
- **region**: where the crop came from, for Paste Back.
- **width**, **height**: the working size, for H3 Image Encode.
- **info**: the region and the size it is worked at.

## Tips
- An empty mask stops the node: paint the area or disconnect the mask.
- The region never grows past the picture: near a border it shifts inwards.
