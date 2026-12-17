# BS H3 Image Register Crop

Lays an edited crop back over the crop it was made from, before you paste it.
An edit often comes back slightly larger or smaller and a few pixels off; pasted like that, every line that crosses the edge of the zone breaks or doubles. This node finds that change of size and position and undoes it.
Put it between the edit and H3 Image Paste Back.

## How to use
1. Connect the decoded edit to **crop**.
2. Connect the **crop** output of H3 Image Crop Region, the crop before the edit, to **reference**.
3. Connect this node's **crop** output to the crop of H3 Image Paste Back.
4. Read **info** to see what was found and whether it was corrected.

## Settings that matter
- **max_change**: the largest change of size or position accepted, as a fraction of the crop. Default 0.05. Beyond it the two are taken as different pictures and the crop passes as it came. 0 switches the node off.

## Outputs
- **crop**: the edit, laid over the reference; or as it came when no correction was needed.
- **info**: the size of the edit against the reference, the shift in pixels, and whether it was corrected and by how much.

## Tips
- The crop is only resampled when the correction helps: one that is already in place passes untouched.
- Changes of exposure or colour in the edit do not confuse it; only size and position are measured.
- After pasting, check the edges of the zone at full size.
