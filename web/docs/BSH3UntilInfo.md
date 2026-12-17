# BS H3 Until Info

Shows what a guide's `until` value really means: the sigma at which the
guide lets go and how many sampler steps run with it. It is a calculator:
nothing has to be wired to it, but it can read your real sigmas.

## How to use
1. Type the guide's `until` in **until**.
2. Set **steps** to your sampler steps, or connect the real schedule to
   **sigmas** for an exact count with any scheduler.
3. Read **info** after the run.
4. To find the `until` for a sigma you have in mind, type that sigma in
   **target_sigma** and read **until_for_sigma**.

## Settings that matter
- **until**: the fraction of sampling during which the guide is obeyed.
- **steps**: used only when **sigmas** is not connected; it assumes the
  `simple` scheduler.
- **shift** (advanced): the video shift of MiniMax H3 Sigma Shift,
  12 by default. Match it to your graph.
- **target_sigma** (advanced): 0 means not used.

## Outputs
- **release_sigma**: the sigma at which the guide lets go.
- **guided_steps**: how many steps run with the guide.
- **until_for_sigma**: the `until` that releases at **target_sigma**
  (the same as **until** when target_sigma is 0).
- **info**: the same in words, plus reference points at this shift.

## Tips
- With shift 12 the guide lets go much later than the number suggests:
  until 0.5 still releases at sigma 0.92, so most of the picture is
  decided after that.
- Use the reference points in **info** (0.25 to 0.95) to choose an
  `until` by the sigma you want.
