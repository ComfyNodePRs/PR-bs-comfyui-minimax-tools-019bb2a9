# Bone-Studio Minimax Tools

Custom nodes that make **MiniMax H3** comfortable to use locally in ComfyUI, for H3 video (FL2VA and Ref2VA)
and for **H3-Image**.

They do the bookkeeping the model is strict about and people get wrong: legal sizes and lengths, prompts in the
official grammar, reference labels that always match the wiring, and a check of the prompt before any GPU time
is spent. They also add a few quality helpers for the start and the end of the graph.

They do **not** replace anything. Encoding, guides, masks, crop and stitch, sigmas and sampling stay with
ComfyUI's own MiniMax H3 nodes and with Nekodificador's NKD nodes. Every
node here sits before or after those and speaks their types.

Two more nodes write the prompts of two audio models used beside the video work, ACE Music V1 Flash for music and Fish Audio
Drama 3 for speech: see [Audio: music and speech](#audio-music-and-speech).

A Bone-Studio tool. 42 nodes in the menus, no extra Python dependencies.

## What you need

| Pack | Why |
| --- | --- |
| ComfyUI 0.48 or newer | The MiniMax H3 and H3-Image nodes live in the core (`comfy_extras/nodes_minimax_h3.py`) |
| NKD nodes | Timeline, guides, AV latent, masks, crop and stitch, temporal crop and stitch, sigma curves |
| [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) | Memory helpers, `MiniMax H3 Prompt Weight` (optional backend of `H3 Image Encode`) |
| [RES4LYF](https://github.com/ClownsharkBatwing/RES4LYF) | The ClownsharK samplers of the H3-Image studio recipe |
| [Bone-Studio Sequence IO](https://github.com/juangea/bs-comfyui-sequence-io) | The frame sequences of the output sets: PNG 16-bit and EXR, any folder, numbered from 1001 |

Only the first one is needed to load the nodes. The others are what the recipes below wire them to.

## Install

**ComfyUI-Manager or the Comfy Registry:** search for **Bone-Studio Minimax Tools** (publisher `bonestudio`,
id `bs-comfyui-minimax-tools`), install and restart ComfyUI. With comfy-cli:

```bash
comfy node install bs-comfyui-minimax-tools
```

**By hand:** clone the repository into `ComfyUI/custom_nodes/` and restart ComfyUI.

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/juangea/bs-comfyui-minimax-tools
```

There is nothing to `pip install`: the pack uses only what ComfyUI already ships. The nodes appear under
**Bone-Studio / MiniMax H3** and **Bone-Studio / MiniMax H3 Image**, with names like `BS H3 Plan`.
The output sets are under *Subgraph Blueprints > Bone-Studio Minimax Tools > Output*.

Every node writes its result on itself after it runs (the plan, the label map, the lint report), so you can
read a graph without opening a preview node.

Every node has a quick help: the orange **?** on its title bar opens how to use it, and ComfyUI's node info
panel shows the same page (`web/docs/<node>.md`). The task prompts also say on the node, as soon as you choose
the task, how many references it takes, which socket of the MultiReference node each one goes into and which
field describes it (`who it is · picture_1`).

## H3 video

### Nodes

| Node | What it does |
| --- | --- |
| **H3 Plan** | Seconds and aspect ratio in; a legal canvas (multiples of 32) and a legal length (17k+5 frames at 24 fps) out, with the duration text the prompt needs. `tier` picks the size: preview, draft, the native 768, and the high-resolution sizes HD, 2K, QHD and 4K (at 16:9: 1920x1088, 2048x1152, 2560x1440, 3840x2176) |
| **H3 Guide Positions** | Times in seconds to guide frame positions that are legal anchors (multiples of 17) |
| **H3 Until Info** | What an `until` value really means: the sigma at which a guide lets go and how many steps run with it |
| **H3 Conform Video** | Any clip to 24 fps, a 17k+5 length and a legal canvas, in one node |
| **H3 Conform Audio** | Fits a recording to a clip: length, lead and tail silence, fade out |
| **H3 Keyframes From Video** | Draft to final: takes frames of a low-resolution draft at legal anchor positions |
| **H3 MultiReference** | Every Ref2VA reference on one node: up to 9 pictures, 3 videos with their sound and 3 audios. The sockets grow as you connect them and are numbered like the labels (`picture_2` is `<Picture 2>`). An optional text says what each one is |
| **H3 Reference** | One reference with every setting as a widget. For the rare case the text of *H3 MultiReference* does not cover; it chains into the same `refs` |
| **H3 Label Map** | Every declared reference with its slot and the label to write in the prompt |
| **H3 Reference Encode** | The prompt and the references, encoded through the core `MiniMax H3 Reference To Video`, each reference in its slot. Type the prompt on the node or connect it: plain words are laid out in the six sections for you |
| **H3 Long Take Encode** | The prompt of a video longer than the model samples at once, for the core `MiniMax H3 Context Windows`. The whole take is written once, by seconds; every window gets the part that happens while it runs, with the references. It also hands out the window length and the overlap |
| **H3 Prompt** | The prompt in plain words, in one node: a text for what is seen and heard and a text for the sound. It writes the three fields for text, first frame, first and last frame or last frame, with the real duration; with `refs` connected, the six sections of a reference prompt |
| **H3 Task Prompt** | The finished prompt and the wiring notes of 23 production tasks. Choose the task and the node shows only the fields of that task, each named for what it is there |
| **H3 Prompt Lint** | Checks a finished prompt, typed on the node or connected: sections, labels, dialogue tags, timing |
| **H3 LLM Brief** | The system prompt and message for any LLM node to write an H3 prompt in the official grammar |
| **H3 Motion Spans** | Finds where a clip moves fast (by default, what stands out against the clip's own peak), works out how long the slowed clip gets and splits the spans into passes that stay inside the trained length |
| **H3 Pass Spans** | Splits a clip into the slowed-clock passes a masked redraw needs and serves them one by one: the spans of each pass for NKD Temporal Crop and the mask emptied outside them |
| **H3 Stable Crop** | A window of context around a moving subject (a head, a whole person, a sign, a logo, a prop) that travels and changes size smoothly, like a hand-made tracking window: a square by default, any shape with `aspect`; enlarged with Lanczos to the size the model works on |
| **H3 Stable Stitch** | Puts the refined crop back through the same window, frame by frame, pasted through the subject's mask with a soft edge that grows outwards |
| **H3 Anchor Frame** | Picks the frame of a stable crop that deserves a still of its own: the one where the subject has the most pixels of its own in the shot |
| **H3 Anchor Insert** | Brings the re-rendered still back to the crop's size, puts it in its frame of the clip and hands it out as the keyframe for the video model |
| **H3 Reverse Clip** | Plays a clip backwards with its mask and its sound, to run a refine backwards in time |
| **H3 Develop** | The finishing grade: tone curve, exposure, contrast, shadows, highlights, saturation, white balance and a `.cube` LUT |

Tasks of **H3 Task Prompt**: character swap, consistent character, head / face swap, background swap, motion
transfer, performance reference, camera transfer, previz render (clay video), restyle, exact voice, voice
timbre, dub / lipsync, insert object, modify detail, digital makeup, remove object, reframe / outpaint,
continuation, extend, bridge two clips, foley, face refine, zone refine.

The pack also keeps the nodes these replace (*H3 Base Prompt*, *H3 Reference Prompt*, *H3 Shot*, *H3 Dialogue Line* and the first *H3 Task
Prompt* and *H3 Image Task Prompt*), marked *(older)*: a workflow saved with them loads and runs as before, and they no longer show in the
node menus.

### The usual chains

One rule runs through all of them: **whatever is enlarged before an inference is enlarged with Lanczos, never with an
upscale model.** That covers the whole shot before the tiles, a draft before its final pass, and the crop of a face or
a zone before its refine. A pixel upscale model flattens surfaces and breaks textures, and the inference that follows
then draws no fine detail on them: the result looks like a watercolour. This counts double for a high-resolution
version. Lanczos leaves a clean, soft base, and the model draws the detail.

Text, first frame or first and last frame:

```
H3 Plan ─► width, height, length ─► MiniMax H3 Image To Video (core)
        └► length ─► H3 Prompt ─► the prompt of the same node
```

**Writing the prompt.** `H3 Prompt` has two texts: `prompt`, what is seen and heard, and `sound`, the ambience and effects (empty = the
natural sound of the scene). Write the shot in plain words, in the order things happen; the node lays it out the way the model expects.

```
A wide shot of the harbour at dawn, a sailor coils a rope. He says: "Viene tormenta."
3.5: a close-up of his hands on the rope
7: The view switches to the empty quay.
```

- **Several shots**: a line that starts with the second of the cut opens a new shot. No extra nodes.
- **Spoken lines**: write them in quotes after *says*, *asks*, *whispers*… They are tagged for you, each speaker with a number; the
  language is the node's `spoken language`, or the one you name (`says in Spanish: "…"`). Text in quotes that nobody says (what a sign
  or a poster says) stays as written.
- With nothing in `sound`, the prompt asks for the natural ambient sound of the scene.
- `start from` says which frames you give the model: none, the first, the first and the last, or the last.
- A prompt that already is in the official layout passes through unchanged, checked.

`style`, `spoken language`, `music` and the reference extras are there when you need them; the last ones sit behind *Show advanced inputs*.

References (Ref2VA):

```
pictures, videos, audios ─► H3 MultiReference ─► H3 Reference Encode ─► positive, latent
                                                  the prompt, typed on it
```

Two nodes are enough. Type the prompt on `H3 Reference Encode` in plain words, naming each reference by its label:
*<Subject 1> walks along a wet street, stops at a bookshop window and turns her head.* The node writes the six sections from the
references and shows the prompt it sent. That box is the only one the node has, so the sound, the music and the style can be lines of
the same text:

```
<Subject 1> walks along a wet street, stops at a bookshop window and says in Spanish: "Está cerrada."
sound: light rain, her footsteps on wet stone, distant traffic
style: Live-action, cinematic
```
 A finished six-section prompt goes through as written. For style, sound and several shots in
their own boxes, write it in `H3 Prompt` with `refs` connected and link it to the encode.

A long take (30 seconds, a minute) with context windows:

```
pictures ─► H3 MultiReference ─► H3 Long Take Encode ─► positive, latent
                                  the take, by seconds     context_length, context_overlap ─► MiniMax H3 Context Windows
```

The model samples a few seconds at once. ComfyUI's `MiniMax H3 Context Windows` samples a longer video in windows that overlap, and
each window is a clip of its own for the model: told the whole story, every window would try to play all of it. `H3 Long Take Encode`
takes the story once, written by seconds, and tells each window the part that happens while it runs:

```
One continuous shot, no cuts. <Subject 1> rows a small boat across a lake at dawn.
0: Close on her hands on the oars, the camera in the boat.
8: The camera rises above the boat and keeps rising.
16: From high above, the boat is a dot that draws a line on the water.
sound: oars, water, birds far away
```

- What comes before the first timed line is told to every window: who is there, where, and that it is one shot.
- A line that starts with a second says what happens from that second until the next one. Write short beats, three to five seconds
  each, and say what goes on in each of them: a beat that lasts across two windows is told to both, and an action written once
  for ten seconds (*the boat turns round*) may be played in each.
- `window` is how many frames the model samples at once: as long as the machine allows at that size. `overlap` is what each window
  shares with the one before. Both, like every H3 length, are 17·n + 5 frames. The `info` output lists the windows, where they join
  and the prompt each one got; when a layout leaves the last window bunched up, it names the even ones nearby
  (30 s: 4 × 209 with 39 of overlap, 3 × 277 with 56, 8 × 124 with 39).
- Wire `context_length` and `context_overlap` into `MiniMax H3 Context Windows` and turn on its `split_conds_to_windows`
  (under *Show advanced inputs*): that switch is what gives each window its own prompt. With `sequential_steps` above 0 the
  first steps are sampled window by window, each one starting from the last frames of the one before (`carry_frames`).
- Keep spoken lines away from the joins.

Connect the references and you are done: `picture_1` is `<Picture 1>`, `video_1` is `<Video 1>`, and a new socket
appears each time you use one. With nothing written, pictures are appearance references, videos are the source video
and audios are a voice timbre. One line per reference says more:

```
picture 1: a woman in her forties with short silver hair
picture 2: environment
video 1: motion of Subject 1
audio 1: voice of Subject 1
```

A described person or object becomes a `<Subject>`: the first described picture is `<Subject 1>`, the next one
`<Subject 2>`. Roles for pictures: appearance, first frame, last frame, keyframe, environment, object, style, look.
Videos: source video, motion, performance, camera, structure, continuation source, appearance. Audios: voice timbre,
exact speech, soundtrack, music, sound effects. The node lists every label when it runs.

`H3 Task Prompt` writes the prompt when the job is one of its tasks. Choose the task and the node changes: a character swap asks *who is
replaced* and *the new character*, a restyle asks *the new look*, a dub *who speaks* and *the new line*. A field left empty writes the
example shown in grey. `your own shot description` takes the whole shot in your words when the task's own sentence is not enough. It returns
the prompt and, in `wiring`, which reference goes where and which settings to use.

Fast motion (De-RoPE) with NKD: `NKD Timeline` → `NKD Temporal Crop` → sampling → `NKD Temporal Stitch`.
`H3 Motion Spans` tells you which stretch to crop. On the slowed clock every redrawn frame is held 4 frames, and
H3 is trained up to 362 frames: about 84 marked frames fit in one pass (with 12 frames of context on each side).
The node's `info` gives the slowed length and, when it is too long, `passes` gives the spans of each pass; chain the
passes, each one fed with the frames the previous one returned.

Face refiner: head mask → `H3 Stable Crop` → `NKD Mask Ops` → `NKD AV Latent` → sampling → `H3 Stable Stitch`.
The head is cut out as a square of context that follows it smoothly (it tracks the head's overall move and size, not
every frame, so the shot's small vibrations stay inside the crop instead of turning into motion the model reads as
errors) and is enlarged to the size the model works on; the head mask, grown and softened, is the context mask the
model may redraw; the character's own face is the reference; a partial denoise redraws it, and the result returns to
the shot through the head mask with a soft edge. `H3 Task Prompt` has the task `face refine (crop, mask, reference)`
for its prompt and wiring.

- The head mask comes from a SAM3 video track of the word `head` (core nodes) or from `NKD Face Mask`. Only its
  position and size steer the square, so it can be rough.
- `size` of `H3 Stable Crop` is the one place where the scale is set: 1024 by default, 0 for no scaling at all (the
  window keeps its own pixels), larger for more. The crop is enlarged with Lanczos, never with an upscale model:
  the detail comes from the refine, not from the enlargement. `info` says by how much the subject was enlarged.
- Masks are soft and grow outwards: `mask_expand` and `mask_feather` on the crop, `expand` and `feather` (16 and 48)
  on the paste. A hard mask leaves a cut across the hair.
- With De-RoPE: `H3 Pass Spans` splits the clip into slowed passes and empties the mask outside each one; the crop
  and its mask go through `NKD Temporal Crop` with the same spans, `NKD AV Latent Mask` keeps the sound, and
  `NKD Temporal Stitch` returns each pass to real time before the paste.

Zone refiner: the same chain for any zone of a finished or upscaled shot that still reads badly: a sign, a logo, a
vehicle's front, a prop, a whole person. A tracked mask of the zone → `H3 Stable Crop` → `NKD Mask Ops` →
`NKD AV Latent` → sampling → `H3 Stable Stitch`. `H3 Task Prompt` has the task `zone refine (crop, mask)`.

- The mask comes from a SAM3 video track of a word (`tram`, `sign`, `logo`, `person`) or from any roto.
- `aspect` of `H3 Stable Crop` gives the window the zone's shape: `from the mask` picks the closest one, a standing
  person is 9:16 or 2:3, a sign 16:9 or 3:2. `size` is then the longest side, and `width` and `height` go to the
  conditioning node.
- `info` warns when the window grows larger than the crop (something that comes towards the camera): there the zone
  would return with less detail than the shot has, so raise `size` or keep the refine to the frames where the zone
  is smaller (`spans` of `H3 Pass Spans`).
- `max_enlarge` of `H3 Stable Crop` is for a zone that is very small in part of the shot (something far away that
  comes closer). Without it a 70 px zone in a 1280 px crop is enlarged 18 times and the model invents what it shows.
  With a limit (4 to 6) the window stops shrinking at `size / max_enlarge` and keeps more of
  the surroundings instead; with `scale` on `follow`, `H3 Stable Stitch` fades the paste out on the frames where the
  zone would need more than the limit and leaves the shot as it is where it would need twice as much. `info` says on
  which frames. 0 (default) is no limit.
- Without a reference the prompt alone guides the redraw (`MiniMax H3 Image To Video` with no frames connected). With
  a clean picture of the sign or the logo as reference (`a reference picture is connected` on, Ref2VA), lettering holds from frame to frame.

Anchor still: a refine at partial denoise keeps what the crop already shows, so a zone that reads badly in every
frame (the inside of a vehicle behind its windscreen, a face in a crowd) has nothing clean to hold on to. Give it one
frame that is right:

1. `H3 Anchor Frame` after `H3 Stable Crop` picks the frame where the subject is largest in the shot (connect
   `crop_mask` when `scale` is `fixed size`). Save its `frame` output.
2. Re-render that frame as a still with H3-Image: the edit workflow at up to 32 MP, where the model resolves the
   most, with the same framing. Clean it by hand if it needs it: it is one picture.
3. `H3 Anchor Insert` takes the still at any size, brings it to the crop's size and puts it in its frame. Encode the
   `crop` it returns, and wire its `first_frame` and `last_frame` outputs to the same inputs of `MiniMax H3 Image To
   Video`: the one that matches the anchor's place carries the still, the other stays empty. While no still is
   connected the crop passes as it is and no keyframe is set, so the same workflow runs as a plain zone refiner.

On the test shot (a tram coming towards the camera, anchor on its last frame, FL2VA with its Pika Flex LoRA, from
0.8) the frames near the anchor took its interior: handrails, window frames and the driver stay drawn and steady,
and the route number is the one in the still. The effect fades with distance from the anchor, and what the still
does not show (here, the destination sign) is refined as before.

- A model that only takes a first frame can lean on a still of the end of the shot by running backwards: `H3 Reverse
  Clip` on the crop and its mask before the refine, the anchor as `first_frame`, and `H3 Reverse Clip` again on the
  result before `H3 Stable Stitch`. Write the prompt for the reversed motion (it moves away instead of coming
  closer). On the test shot this gave the same result as `last_frame` forward, which is one sampling step simpler.
- When the best frame is inside the clip, both outputs stay empty. Cut the clip at that frame and refine the two
  halves: the still is the last frame of the first and the first frame of the second.
- The `anchor` output also feeds `Add Guide for MiniMax H3`. With `frame_idx` -1 it gave the same result as
  `last_frame` on the test shot. In the middle of a clip it holds its own frame only on a guide position (a
  multiple of 17: 33 dB against the still at frame 68, 22 dB at frame 61), and the frames around it take little of
  its detail, so the still shows as a single sharper frame: use it at an end.

### The master pipeline: finishing every shot

Whatever recipe made a shot, it goes through the same finishing steps before it is delivered, always in this order:

| Stage | What it does | Settings that matter |
| --- | --- | --- |
| 1. De-RoPE | *H3 Motion Spans* finds the fast stretches, *NKD Temporal Crop* slows them down, a low-noise pass redraws them and *NKD Temporal Stitch* returns them to the shot | 8 steps from sigma 0.8, `er_sde`; `max_sigma` lower keeps more of the original |
| 2. Upscale | Lanczos to the final size, then *Video Tiled Refine* redraws the whole shot in tiles | 2048x1152 from a 1344x768 shot, scaled to cover and cropped at the centre (6 px off the top and the bottom); sigmas `0.571, 0.333, 0`, `lcm`; tiles 768, overlap 96 |
| 3. Face refine | *H3 Stable Crop* cuts a smooth square around the head, a partial denoise redraws it with the character's face as reference, *H3 Stable Stitch* pastes it back | crop 1024; sigmas `0.8, 0.571, 0.333, 0`; context mask expand 64 / feather 32; paste expand 16 / feather 48 |
| 4. De-RoPE again | Only when the enlarged shot still smears a fast move: the same spans on the slow clock, redrawn in tiles at the final size | off by default; sigmas `0.571, 0.333, 0`, `lcm` |

- **One model for all of it**: Ref2VA + Pika Ref2VA. The character's picture (`<Picture 1>`) and two frames of the
  shot (`<Picture 2>`, `<Picture 3>`) go in as references at every stage, so identity holds from the first pass to
  the last. One prompt describes the shot as it is and serves stages 1, 2 and 4.
- **Enlarge with Lanczos, never with an upscale model**, before a re-inference: a pixel upscale model flattens the
  texture the next pass builds on. The face crop is enlarged with Lanczos too.
- **A stage that is off is not computed.** Stages 1 and 4 also step aside on their own when *H3 Motion Spans* finds
  no fast stretch, so a calm shot only runs the upscale and the face.
- **How to work with it**: run with stage 4 off and look at the result in motion. If a fast move still smears, turn
  stage 4 on and run again: the first three stages stay in memory and only the new one is computed.
- A start above 0.571 in the upscale redraws more and begins to change objects in the background; keep it for the
  face, where the reference holds identity.
- A long shot at 2K is safer in two halves with a few frames of overlap, joined on a frame they share: a straight cut
  when the shot moves, a crossfade of a few frames when it is still (on a moving shot a crossfade softens those frames).
- **A draft is not a shot yet.** A 480p draft goes to 2048x1152 by a full re-inference
  first (Lanczos to the final size, then every frame drawn again with its references): there the whole frame is inferred
  again, which draws what the draft lacks; the tiles of stage 2 keep a finished shot as it is and would leave a draft
  soft.

## H3-Image

### Nodes

| Node | What it does |
| --- | --- |
| **H3 Image Plan** | A legal canvas from an aspect ratio and a megapixel target |
| **H3 Image Prepare** | Brings the picture you are going to edit to a megapixel target on the 32 px grid |
| **H3 Image MultiReference** | Every reference picture on one node. `picture_1` is `<Picture 1>`, the picture being edited; the sockets grow as you connect them. An optional text says what each one brings: `picture 2: garment, the camel wool coat` |
| **H3 Image Reference** | One reference picture with every setting as a widget, for the rare case the text does not cover |
| **H3 Image Label Map** | Every picture with its slot and its `<Picture>` / `<Subject>` labels |
| **H3 Image Encode** | Encodes prompt and pictures; returns model, positive, zeroed negative, latent and a report. Type the prompt on the node or connect it |
| **H3 Image Caption** | A text-to-image caption in the order of the official guide, with exact on-image text |
| **H3 Image Edit Brief** | The three-part edit paragraph, written from the declared references |
| **H3 Image Task Prompt** | The finished prompt of 28 still-image tasks. Choose the task and the node shows only the fields of that task; a second output gives the same task as one short instruction |
| **H3 Image Prompt Lint** | Checks a prompt, typed on the node or connected: labels that point at nothing, raw enhancer JSON, format slips |
| **H3 Image LLM Brief** / **H3 Image Parse Enhanced** | Write prompts with any chat model and read its answer back |
| **H3 Image Split Grid** | Cuts a storyboard or a sheet into its panels |
| **H3 Image Crop Region** / **H3 Image Paste Back** | Work on a region of a large picture and put it back with a feathered edge |
| **H3 Image Register Crop** | Lay the edited crop back over the original before pasting: undoes the small change of size and position an edit comes back with |
| **H3 Image Inpaint Mask** | A painted mask, grown and snapped to the latent grid |

### Rules that decide the result

- **Size.** Work from 8 MP up; 4 MP is too small for this model. Native is about 16 MP and the studio runs it
  up to 32 MP. Both sides in multiples of 32.
- **Seed.** When you edit a picture you generated, never reuse the seed that made it. The same noise on the
  same canvas comes back as coloured speckle and the edit sticks to the source.
- **Pictures.** `<Picture 1>` is the picture on `picture_1`. 1024 px on the short edge is the floor for a
  reference, 2048 px when identity matters.
- **Negative.** These are distilled models: the negative is a zeroed conditioning. `H3 Image Encode` returns it.
- **Enlarging.** A picture or a crop that has to grow before it is edited or rendered again grows with Lanczos, never
  with an upscale model: it flattens the texture the next render builds on.

### Sampling: the studio recipe

Six steps in two samplers (RES4LYF), on a sigma curve drawn with `NKD Sigmas Curve`:

| Stage | Settings |
| --- | --- |
| Sigmas | 1.0, 0.977, 0.897, 0.746, 0.520, 0.240, 0.0 |
| `ClownsharKSampler` | `linear/euler`, eta 0.85, **2 steps**, CFG 0.7 |
| `ClownsharkChainsampler` | `linear/euler`, eta 1, CFG 1, the remaining steps |
| `ClownOptions Sigma Scaling` on the chain sampler | `s_noise` 0.95: the re-noise strength |

The first sampler's CFG can go up to 0.85 for a more stable picture. Conditioning goes through
`MiniMax H3 Prompt Weight` (KJNodes), which also reads `(word:1.3)` weights and `[a|b]` blends: set
`backend` to `KJ Prompt Weight` in `H3 Image Encode`, connect the model, and sample with the model it returns.

The official template (plain `KSampler`, 6 steps, CFG 1, `euler` + `simple`) also works and is what the
`core` backend is for.

### The usual chain

```
H3 Image Prepare ─► H3 Image MultiReference ─► H3 Image Task Prompt / Edit Brief
        other pictures ─┘                  └► H3 Image Encode ─► model, positive, negative, latent
                                                               └► the two ClownsharK samplers ─► VAE Decode ─► H3 Develop
```

Text to image needs one node for the prompt: type it on `H3 Image Encode`. `H3 Image Caption` is there when you prefer one field per
thing (subject, setting, composition, lighting, style).

One line per picture is enough, and none is needed for a plain edit of `picture_1`:

```
picture 1: the woman
picture 2: garment, the camel wool coat
picture 3: lighting | to: the whole scene
```

Roles: edit base, character, object, garment, environment, text / logo, style, palette, lighting, pose, layout,
material. `light` sends a picture at its smallest size; after `|` you can add `keeps: …`, `changes: …` and `to: …`.

### The last step: detail refine with SeedVR2

A finished still, looked at 100 %, is often soft or has a drawn surface. SeedVR2 **adds detail** to it: it redraws
that surface (skin, hair, fabric, stone, foliage) with no prompt and in one step, and the still comes out looking
photographed.

```
finished still ─► SeedVR2 Refine (same size in, same size out) ─► save
```

**SeedVR2 is not used to upscale.** The picture goes in and comes out at the size it has, whatever that size is,
and nothing is enlarged in front of it. Asked to enlarge, SeedVR2 makes up detail that does not hold; asked only to
refine what is there, it is very good.

| Setting | Value |
| --- | --- |
| Model | SeedVR2 7B sharp, int8 (`seedvr2_7b_sharp_int8_convrot`), VAE `seedvr2_ema_vae_fp16` |
| Sampling | `euler`, **1 step**, CFG 1, denoise 1.0, seed 0 |
| `pre_blur` | a small blur, in pixels, on the copy the model sees; **set by the resolution** (table below) |
| Colour | `wavelet`, radius 32, against the unblurred picture: tones and colour stay the source's |
| VAE | tiled, 512 px tiles with 64 px of overlap |
| Big pictures | the fewest windows that fit the card, 128 px of feathered overlap: about 21 MP per window on 24 GB, so 32 MP goes in two, in about half a minute |
| After it | no blend, no grain, no mask |

The pre-blur is what makes the model rebuild the surface instead of only sharpening it. It is measured in pixels,
so the right amount follows the resolution: more on a big picture, less on a small one.

| Picture | `pre_blur` |
| --- | --- |
| 64 MP (8192 px a side) | **1.5** |
| 32 MP (about 7700 px on the long side) | **1.5**; 0.75 for a gentler redraw |
| 16 MP (about 5500 px) | **0.75** |
| 8 MP (about 3840 px) | **0.2**; up to 0.4 when there is no close face or fine pattern to keep |
| 2 MP (about 1920 px) | **0 to 0.2** |

Too much blur for the size and small things get redrawn (an eye's colour, a tie's pattern, the weave of a cap);
too little and the picture is sharpened and little else. Between two sizes, take the lower value.

- **It goes at the end of the generation**: generate, change what has to change and fix identity and faces
  first; refine once. The small local retouches (a logo, a label, a line of lettering) come after it, as zone
  edits on the refined picture.
- **Not on reference pictures**: a picture that is going to be used as a reference is not refined, because
  SeedVR2 redraws its fine detail, small text and labels included.
- **Check at 100 %**: small lettering, logos, a pattern, a mole or a far face can come back different. Repair
  lettering and logos on the result with a zone edit; if a face or a pattern moved, lower `pre_blur` and run
  it again.
- The same refine with ComfyUI's own nodes (the official SeedVR2 template plus `Blur Image` in front and
  `Post-Process SeedVR2 Output` reading the unblurred picture) does for pictures that fit the card in one window.

SeedVR2 and its weights are under the Apache 2.0 licence. The files go in `models/diffusion_models` and
`models/vae`.

## H3 Develop and LUTs

`H3 Develop` is the last node of a graph. In this order: white balance and exposure in linear light, the tone
curve on L*, contrast, shadows and highlights, saturation, and the LUT.

- The default curve lifts the crushed shadows of H3 decodes without touching colour. `none` switches it off.
- Contrast pivots on mid grey and never clips black or white.
- LUTs are `.cube` files, 1D or 3D. Put them in `ComfyUI/models/luts` or in this pack's `luts/` folder and
  pick them from the list, or type a full path in `lut_path`. `lut_strength` mixes the result; `lut_order`
  puts the LUT before or after the grade.
- `luts/bs_warm_print.cube` is a sample look (soft print contrast, warm highlights, cool shadows) to try the
  control with. With every control at neutral and no LUT the node returns its input untouched.

## Outputs: light video, master video or frames

A video that is saved small and opened again by the next step loses detail every time, and a still taken from it carries
the blocks of the compression into whatever refines it. So the pack brings **four output sets**, and you choose which
ones write:

| Set | What it writes | For |
| --- | --- | --- |
| **BS Output - Light Video (H.264)** | One mp4, H.264 at crf 18, sound inside | Review and sharing: fast and small |
| **BS Output - Master Video (ProRes)** | ProRes 422 HQ, 10-bit, in a mov. With it, the sound as FLAC and an H.264 preview | Editing, grading and any later step that reads the video again |
| **BS Output - Frames (PNG 16-bit)** | A lossless PNG sequence in its own folder, numbered from 1001. With it, the sound as FLAC and an H.264 preview | Compositing, and the cleanest source for a refine or an anchor still |
| **BS Output - Frames (EXR 32-bit)** | A float EXR sequence, converted to linear, numbered from 1001. With it, the sound as FLAC and an H.264 preview | Compositing in linear light |

Each set is one node with `images`, `audio`, `fps` and a name. They are **subgraph blueprints**, in the node library of
any workflow: search `BS Output`, or open *Subgraph Blueprints > Bone-Studio Minimax Tools > Output*, and wire `images` and
`audio`. ComfyUI reads them from this pack's `subgraphs/` folder. Double-click a set to see or change what is inside.
Several can run in the same queue.

- **Light video**: the quality is the `crf` of the *Save Video* node inside the set; lower is better and larger.
- **Master video**: `chroma` 422 writes ProRes 422 HQ (about 100 Mbps at 1344x768); 444 writes ProRes 4444 (about 150 Mbps).
  The mov carries the sound as AAC, which is why the lossless FLAC comes with it.
- **Frames**: `folder` is a subfolder of ComfyUI's output, or a full path Bone-Studio Sequence IO is allowed to write to;
  `filename` is the name with `####` for the number. `video_prefix` names the preview and the sound. A 16-bit PNG at 1344x768 is about 3.7 MB a frame and a float
  EXR about 9.5 MB; set `pixel_type` to `half` for 16-bit float at about half the size.
- **Reading them back** without loss: *Load Video* opens the ProRes master; the *Load PNG Sequence* and *Load EXR Sequence*
  nodes of Bone-Studio Sequence IO open a folder of frames as images, with their frame rate.
- The frame sets use Bone-Studio Sequence IO, and its EXR writer needs the `OpenEXR` Python module in ComfyUI's environment.
  Without that pack, ComfyUI's own *Save Image (Advanced)* also writes 16-bit PNG and 32-bit float EXR, with ComfyUI's
  numbering.
- `audio` is required by the master and frame sets, because they save it. For silent pictures use the light video, or
  delete the *Save sound* node inside the set.

## Audio: music and speech

Two models that are not MiniMax's sit beside the video work: **ACE Music V1 Flash** writes songs and instrumentals, and **Fish Audio
Drama 3** speaks a text in the voice of a short clip, played the way the text directs it. Each one has a prompt node in this pack, under
`Bone-Studio/Audio/Prompt`.

| Node | What it writes |
| --- | --- |
| **ACE Music Song** | The description of the sound, the lyrics with their section tags, and the plan that fixes tempo, key, metre and language. Its outputs go to `caption`, `lyrics`, `plan` and `duration` of ComfyUI's ACE Music Flash nodes |
| **Drama 3 Script** | The script with its direction tags: for each line who speaks, how it is played and the sound before it. Its output goes to the text of `Drama 3 Generate` |

Both only write text, show the finished text when they run, and say in `check` what the model would misread.

ComfyUI has no local node for Drama 3 (its own Fish Audio nodes call the paid API): `Drama 3 Generate` comes from the pack
ComfyUI-Drama3 by PedroMarinhoDev, which installs no Python packages. Each model has a community licence of its own, with a revenue
ceiling for commercial use.

### Directing Fish Audio Drama 3

Drama 3 is directed inside its text. Everything below is ordinary text typed in the line; the node writes the first three for you.

- **Who speaks**: `<|speaker:0|>` to `<|speaker:15|>` opens a line. Speaker N uses the voice wired to `voiceN`.
- **Delivery of a whole line**: a few words in square brackets before it. `[with heavy, deflated sadness] We didn't make it.`
- **A sound or a silence where it happens**: `Well [sighs] fine, you win. [laughs]` Others: `[pause]` `[gasps]` `[clears throat]`
  `[hesitates]`.
- **Only some words**: `Promise me <whisper>you won't tell her</whisper>.` Also `<slow>...</slow>` and `<emphasis>...</emphasis>`.
- **Language hint**: `[language: es]` after the line. It is never spoken, and each line is still spoken in the language it is written in.
- **Length hint**: `[audio tokens: 65]` after the line asks for about 3 s; there are about 21.5 tokens per second.

Every direction is free natural language, so any wording works. Keep each one short, on one line, with no brackets inside brackets.
Text in round parentheses is read aloud. The voice clip sets the base: a flat clip gives flatter takes, so for a strong emotion clone
from a clip that already has some. Keep `top_k` at 0 in `Drama 3 Generate`.

Each line of the script is a take of its own, and each seed is another reading. Now and then a take comes out empty and its line is
missing from the result: change the seed and run again.

The delivery menu of the node, and what each choice writes:

| Delivery | Written before the line |
| --- | --- |
| excited | `[with bright eager excitement]` |
| happy | `[warm and happy, smiling]` |
| amused | `[amused, holding back a smile]` |
| laughing | `[laughing]` |
| tender | `[tender and close, almost a murmur]` |
| sad | `[with heavy, deflated sadness]` |
| tired | `[tired, worn out, almost giving up]` |
| nervous | `[nervous, hesitant]` |
| frightened | `[frightened, short of breath]` |
| urgent | `[urgent, low voice, in a hurry]` |
| surprised | `[surprised, caught off guard]` |
| angry, contained | `[with cold, contained anger]` |
| angry, shouting | `[furious, almost shouting]` |
| firm | `[firm and commanding]` |
| icy calm | `[icy calm, as if you already accepted it]` |
| whispering | `[whispering]` |

The last choice, *your own words*, takes whatever you type. The sound menu offers `pause`, `long pause`, `sighs`, `breathes in`, `gasps`,
`laughs`, `chuckles`, `scoffs`, `sobs`, `clears throat` and `hesitates`.

### Writing a song for ACE Music V1 Flash

- **Description**, most telling first: genre and style, the voice (gender, register, manner), the instruments that carry the song, mood
  and energy, production, tempo. Describe the sound rather than naming an artist, and avoid contradictions. English descriptions with
  lyrics in the language of the song are the safest combination.
- **Lyrics**: sections that open with a tag in square brackets, one sung phrase per line. The tags the model knows best: `[Intro]`,
  `[Verse 1]`, `[Verse 2]`, `[Pre-Chorus]`, `[Chorus]`, `[Post-Chorus]`, `[Bridge]`, `[Breakdown]`, `[Instrumental Break]`,
  `[Guitar Solo]`, `[Interlude]`, `[Final Chorus]`, `[Outro]`.
- **Arrangement notes** go inside the tag, after a dash: `[Chorus - Full Band, Confident Male Vocals, Bright Guitars]`.
- **A section without lines is an instrumental passage**: `[Guitar Solo - Twangy Telecaster Lick]`. No lyrics at all give an instrumental.
- **Backing voices and ad-libs** go in parentheses, and are sung: `(oh yeah)`. Vocalizations are written out: `Na na na`.
- The model sings what is written: write the chorus again where it returns. Lyrics that do not fit the duration are rushed or left out.
- **Tempo, key, metre and language**: words in the description only suggest them. The plan fixes them: `bpm: 84`, `keyscale: D minor`,
  `timesignature: 4`, `language: es`. Keys are spelled `B♭ major` or `F# minor`; the metre is the beats per bar, 3, 4 or 6. A plan
  without a language is sung as English, so the node asks for it whenever one of the others is fixed.
- Description and lyrics together hold 4,096 characters. A song runs up to 600 s and may end a little earlier than asked. Each seed is
  another song for the same words.

## Tests

```
python -m pytest tests -q
```

The grammar, the grids, the presets and the media helpers are pure functions and are tested without ComfyUI.
The node tests use torch and a stand-in for the core nodes. The workflow tests read workflows from the folder
named in the `BSMT_WORKFLOWS` environment variable and are skipped when it is not set.

Questions and bug reports: [issues](https://github.com/juangea/bs-comfyui-minimax-tools/issues).

## Licence

GPL-3.0-only. See [LICENSE](LICENSE) and [NOTICE](NOTICE). "Bone-Studio" is a trademark of Enob-Studio S.L.
and is not covered by the GPL.
