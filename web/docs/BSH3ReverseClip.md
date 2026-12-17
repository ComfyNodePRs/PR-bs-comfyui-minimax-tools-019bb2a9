# BS H3 Reverse Clip

Plays a clip backwards, with its mask and its sound. Used twice around a
refine, it lets a model that only takes a first frame lean on a still of
the end of the shot.

## How to use
1. Connect the crop's frames to **images**, its mask to **mask** and its
   sound to **audio** (both optional).
2. Run the refine on the reversed clip, with the still of the shot's last
   frame as first_frame.
3. Write the prompt for the reversed motion (it moves away instead of
   coming closer).
4. Put a second H3 Reverse Clip on the result, before H3 Stable Stitch.

## Outputs
- **images**: the frames in reverse order.
- **mask**: the mask in reverse order. A single mask passes as it is;
  with no mask connected it is an empty (black) mask.
- **audio**: the sound backwards, so it stays in step with the picture.
  Nothing when no audio was connected.

## Tips
- Always reverse the result again before H3 Stable Stitch, or the paste
  runs against the shot.
- With a model that takes a last frame, the still as last_frame on the
  clip as it is gives the same thing more simply.
