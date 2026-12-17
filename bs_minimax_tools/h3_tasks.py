# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Task presets: a ready MiniMax H3 prompt skeleton for each production task, with its wiring.

Every preset declares the references it expects (so the labels are numbered exactly as ComfyUI core will
number them), which route it belongs to, and the fixed lines of the prompt. The user supplies a few
short strings: `subject` (who or what the task acts on), `target` (what it becomes, what is added, the
new look or place) and `detail` (placement, setting or the action), plus dialogue when the task speaks.

Routes:
  ref     Ref2VA six-section prompt for MiniMaxH3ReferenceToVideo.
  masked  The source clip lives in a masked AV latent (NKD AV Latent); the prompt describes the final shot.
  base    Three-field prompt for MiniMaxH3ImageToVideo.

Pure Python, no torch and no ComfyUI imports. Recipes marked `validated=False` are starting points
derived from the official prompt grammar.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from . import h3_grammar as G


@dataclass
class TaskContext:
    subject: str = ""
    target: str = ""
    detail: str = ""
    scene: str = ""            # full shot description; replaces the preset's default body when given
    dialogue: str = ""
    language: str = "English"
    voice: str = ""            # delivery, e.g. 'in a low, steady voice'
    style: str = ""
    soundscape: str = ""
    music: str = "N/A"
    seconds: float = 5.17
    source_has_audio: bool = True
    use_image: bool = True


@dataclass
class TaskResult:
    prompt: str
    route: str
    wiring: list
    tips: list
    specs: list = field(default_factory=list)
    validated: bool = False

    def wiring_text(self) -> str:
        head = {"ref": "Route 1 - references (Ref2VA, MiniMax H3 Reference To Video)",
                "masked": "Route 2 - masked AV latent (NKD Mask Ops -> NKD AV Latent)",
                "base": "Base prompt (MiniMax H3 Image To Video)"}[self.route]
        lines = [head] + ["- " + w for w in self.wiring]
        if self.tips:
            lines += ["", "Tips:"] + ["- " + t for t in self.tips]
        if not self.validated:
            lines += ["", "Starting point: built from the official prompt grammar; tune it on your shot."]
        return "\n".join(lines)


def _s(text: str, default: str) -> str:
    text = G._one_line(text).rstrip(".")
    return text or default


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def _dur(ctx: TaskContext) -> str:
    return ("%.0f" % ctx.seconds) if abs(ctx.seconds - round(ctx.seconds)) < 0.26 else ("%.1f" % ctx.seconds)


def _say(ctx: TaskContext, speaker: str, sid: int = 1, extra: str = "") -> str:
    """'<Subject 1> (S1) says in a low voice, <d>[English] ...</d>' or '' when there is no dialogue."""
    text = G._one_line(ctx.dialogue)
    if not text:
        return ""
    voice = G._one_line(" ".join(x for x in (extra, ctx.voice) if x)).rstrip(".,")
    return "%s (S%d) says%s, <d>[%s] %s</d>" % (speaker, sid, " " + voice if voice else "", ctx.language, text)


def _fill(text: str, specs) -> str:
    """Resolve {img0} {vid0} {vid0_audio} {aud0} placeholders from the preset's own references."""
    ordered = G.assign_labels(specs)
    table, n = {}, {"image": 0, "video": 0, "audio": 0}
    for s in ordered:
        i = n[s.kind]
        n[s.kind] += 1
        if s.kind == "image":
            table["img%d" % i] = s.labels["picture"]
        elif s.kind == "video":
            table["vid%d" % i] = s.labels["video"]
            if s.has_audio:
                table["vid%d_audio" % i] = s.labels["audio"]
        else:
            table["aud%d" % i] = s.labels["audio"]
    for k, v in table.items():
        text = text.replace("{%s}" % k, v)
    return text


_SPOKEN = re.compile(r"(?:^|(?<=[.!?] ))([^.!?]*?\(S\d+\)[^<]*<d>.*?</d>)", re.S)


def _shot_text(ctx, body: str) -> str:
    """The user's own scene when there is one, else the preset's shot. A filled-in dialogue is never lost: when the
    scene does not carry a <d> line of its own, the preset's spoken sentence is added at its end."""
    scene = ctx.scene.strip()
    if not scene:
        return body
    spoken = _SPOKEN.search(body) if G._one_line(ctx.dialogue) and "<d>" not in scene else None
    if spoken:
        scene = scene.rstrip() + ("" if scene.rstrip()[-1:] in ".!?" else ".") + " " + spoken.group(1).strip()
    return scene


def _ref_prompt(ctx, specs, types, definitions, summary, retention, body, soundscape):
    shot = _shot_text(ctx, body)
    types = G.infer_task_types(G.assign_labels(specs)) or types      # the prefix always follows the declared references
    parts = [
        "subject_definitions:\n" + "\n".join(definitions),
        "summary:\n%s %s" % (G.task_prefix(types), summary),
        "retention_analysis:\n" + "\n".join(retention),
        "detailed_description:\n" + ((G._one_line(ctx.style).rstrip(".") + ".\n") if G._one_line(ctx.style) else "")
        + "[Shot 1] " + G._one_line(shot),
        "overall_soundscape:\n" + (G._one_line(ctx.soundscape) or soundscape),
        "non_diegetic_music:\n" + (G._one_line(ctx.music) or "N/A"),
    ]
    return _fill("\n\n".join(parts), specs)


def _base_prompt(ctx, body, soundscape):
    shot = _shot_text(ctx, body)
    return G.build_base_prompt("t2va", [G.Shot(shot)], G._one_line(ctx.soundscape) or soundscape, ctx.music, ctx.style)


# ───────────────────────────────────────────────────────────── presets (Ref2VA)
def _consistent_character(ctx):
    subject, action = _s(ctx.subject, "the person"), _s(ctx.target, "stands in a quiet street and looks at the camera")
    specs = [G.RefSpec("image", "appearance", subject=1, subject_desc=subject)]
    say = _say(ctx, "<Subject 1>")
    return TaskResult(_ref_prompt(
        ctx, specs, ["reference generation"],
        ["<Subject 1> is %s depicted in {img0}. Use the picture exclusively as a reference for identity, face, hair and "
         "clothing, not as the opening frame." % subject],
        "A %s-second shot. <Subject 1> %s." % (_dur(ctx), action),
        ["<Subject 1> (appears in [Shot 1]): fully_preserved - identity, face, hair and clothing are retained; pose, "
         "setting and framing are new."],
        "A medium shot of <Subject 1>, %s. <Subject 1> %s.%s" % (subject, action, " " + say if say else ""),
        "Natural ambience of the location."), "ref",
        ["character portrait or sheet -> ref_image_0 (ref_image_size: max)"],
        ["Repeat the character's key traits in every shot.", "With references use 20-25 steps without a turbo LoRA."],
        specs, validated=True)


def _character_swap(ctx):
    subject, target = _s(ctx.subject, "the main performer"), _s(ctx.target, "the new character")
    specs = [G.RefSpec("video", "source video", has_audio=ctx.source_has_audio),
             G.RefSpec("image", "appearance", subject=1, subject_desc=target)]
    defs = ["<Subject 1> is %s depicted in {img0}." % target,
            "{vid0} is the source video; %s in it is the performer to replace." % subject]
    ret = ["{vid0}: partially_preserved - motion, pose, framing, set and timing are kept; the identity of %s is discarded." % subject,
           "<Subject 1> (appears in [Shot 1]): fully_preserved - identity, face, hair, outfit and proportions are retained."]
    types = ["video editing"]
    if ctx.source_has_audio:
        defs.append("{vid0_audio} is the original soundtrack of {vid0}.")
        ret.append("{vid0_audio}: fully_copy - {vid0_audio} is reused 1:1 as the target video's complete final audio track.")
        types.append("audio reuse")
    wiring = ["source video (24 fps, 17k+5 frames) -> ref_video_0", "character sheet -> ref_image_0"]
    if ctx.source_has_audio:
        wiring.insert(1, "audio of the source video -> ref_video_audio_0")
    return TaskResult(_ref_prompt(
        ctx, specs, types, defs,
        "The target video is an edited version of {vid0}. Replace only %s with <Subject 1>; camera, background, lighting, "
        "objects and all other people stay unchanged." % subject,
        ret,
        "The same shot as {vid0}. <Subject 1>, %s, performs exactly the action of %s: same pose, gestures, timing and "
        "position in frame. The reference sheet and its background are not shown." % (target, subject),
        "The original soundtrack of the source video." if ctx.source_has_audio else "Ambience matching the source scene."),
        "ref", wiring,
        ["Describe the original pose and action, or they are not copied.", "One character per pass; 4-5 s clips hold identity best.",
         "If the background drifts, switch to the masked route with a character mask."], specs)


def _motion_like(ctx, role, what, ignored):
    subject, where = _s(ctx.subject, "the character"), _s(ctx.detail or ctx.target, "in the same kind of space")
    specs = [G.RefSpec("image", "appearance", subject=1, subject_desc=subject), G.RefSpec("video", role, subject=1)]
    noun = "motion" if role == "motion" else "performance"
    return TaskResult(_ref_prompt(
        ctx, specs, ["reference generation"],
        ["<Subject 1> is %s whose appearance comes from {img0} and whose %s comes from {vid0}." % (subject, noun)],
        "<Subject 1> performs the %s from {vid0} %s, with the same timing." % (noun, where),
        ["<Subject 1> (appears in [Shot 1]): fully_preserved - design, face, clothing and proportions are retained.",
         "{vid0}: attribute_transfer - %s only; %s are ignored." % (what, ignored)],
        "<Subject 1>, %s, performs the %s of {vid0} %s. Every move keeps the timing of {vid0}." % (subject, noun, where),
        "Sounds of the movement in the described space."), "ref",
        ["character image -> ref_image_0", "%s video (24 fps, 2-15 s, 17k+5 frames) -> ref_video_0" % noun],
        ["The text encoder sees the video at 2 fps: describe fast gestures yourself, with times.",
         "Same framing and duration as the reference give the most faithful transfer."], specs)


def _motion_transfer(ctx):
    return _motion_like(ctx, "motion", "body motion, rhythm and camera path", "its performer and location")


def _performance(ctx):
    return _motion_like(ctx, "performance", "gestures, facial acting and timing of the performance", "wardrobe, room and lighting")


def _camera_transfer(ctx):
    subject, action = _s(ctx.subject, "the subject"), _s(ctx.target, "stays in place")
    specs = [G.RefSpec("image", "appearance", subject=1, subject_desc=subject), G.RefSpec("video", "camera")]
    return TaskResult(_ref_prompt(
        ctx, specs, ["reference generation"],
        ["<Subject 1> is %s depicted in {img0}." % subject, "{vid0} is the camera-movement reference."],
        "<Subject 1> %s while the camera repeats the move of {vid0}." % action,
        ["<Subject 1> (appears in [Shot 1]): fully_preserved - identity, face, hair and clothing are retained.",
         "{vid0}: attribute_transfer - camera path, framing changes and pacing only; its subjects and location are ignored."],
        "<Subject 1>, %s, %s. The camera follows the path and pacing of {vid0}." % (subject, action),
        "Natural ambience of the location."), "ref",
        ["subject image -> ref_image_0", "camera-move video -> ref_video_0"],
        ["Also name the move in words (push in, arc right...): the video is seen at 2 fps."], specs)


def _voice(ctx, exact):
    subject, where = _s(ctx.subject, "the speaker"), _s(ctx.detail or ctx.target, "looking at the camera in a quiet room")
    specs = [G.RefSpec("image", "appearance", subject=1, subject_desc=subject),
             G.RefSpec("audio", "exact speech" if exact else "voice timbre", subject=1)]
    if exact:
        defs = ["<Subject 1> is %s depicted in {img0}." % subject, "{aud0} is the exact speech of <Subject 1> (S1)."]
        ret = "{aud0}: fully_copy - {aud0} is reused 1:1 as the target video's complete final audio track."
        say = _say(ctx, "<Subject 1>") or "<Subject 1> (S1) says, <d>[%s] WRITE THE EXACT WORDS OF THE RECORDING HERE.</d>" % ctx.language
        body = "A medium close-up of <Subject 1>, %s, %s. %s The lips articulate every word in sync with {aud0}." % (subject, where, say)
        summary = "<Subject 1> speaks the line from {aud0} %s." % where
        sound = "Only the voice from {aud0} in a quiet room."
        wiring = ["character image -> ref_image_0", "final voice recording -> ref_audio_0",
                  "clip length = recording + about 0.5 s (BS H3 Conform Audio)"]
        tips = ["Leave about 0.5 s of silence before the first syllable.",
                "Re-mux the original recording at the end (Create Video): the copied voice can come out slightly altered.",
                "For a hard lock use the audio as a guide at frame 0 (NKD MiniMax Guides) or NKD AV Latent with audio keep."]
    else:
        defs = ["<Subject 1> is %s depicted in {img0}." % subject, "{aud0} is the voice-timbre reference for <Subject 1> (S1)."]
        ret = "{aud0}: reference - its vocal timbre guides the voice of <Subject 1> without copying the original signal."
        say = _say(ctx, "<Subject 1>", extra="in the voice referenced from {aud0}") or \
            "<Subject 1> (S1) says in the voice referenced from {aud0}, <d>[%s] WRITE THE NEW LINE HERE.</d>" % ctx.language
        body = "A medium close-up of <Subject 1>, %s, %s. %s" % (subject, where, say)
        summary = "<Subject 1> speaks a new line %s, using {aud0} as the voice-timbre reference." % where
        sound = "A quiet room tone under the voice."
        wiring = ["character image -> ref_image_0", "about 4 s of clean voice -> ref_audio_0"]
        tips = ["Do not transcribe the sample: only its timbre matters.", "End the spoken line with a period and always fill overall_soundscape.",
                "This is the least stable mode: try several seeds, without a turbo LoRA."]
    return TaskResult(_ref_prompt(
        ctx, specs, ["reference generation", "audio reuse" if exact else "audio reference"], defs, summary,
        ["<Subject 1> (appears in [Shot 1]): fully_preserved - identity, face, hair and clothing are retained.", ret],
        body, sound), "ref", wiring, tips, specs, validated=not exact)


def _exact_voice(ctx):
    return _voice(ctx, True)


def _voice_timbre(ctx):
    return _voice(ctx, False)


def _restyle(ctx):
    look = _s(ctx.target, "hand-painted watercolor animation")
    specs = [G.RefSpec("video", "source video", has_audio=ctx.source_has_audio)]
    defs, ret, types = ["{vid0} is the source video being edited."], \
        ["{vid0}: partially_preserved - composition, motion and timing are kept; the rendering style changes."], ["video editing"]
    wiring = ["source video -> ref_video_0"]
    style_of = ""
    if ctx.use_image:
        specs.append(G.RefSpec("image", "style"))
        defs.append("{img0} is the visual style reference.")
        ret.append("{img0}: weak_reference - only the rendering style and palette are followed.")
        wiring.append("style image -> ref_image_0")
        style_of = " in the style of {img0}"
    if ctx.source_has_audio:
        defs.append("{vid0_audio} is the original soundtrack of {vid0}.")
        ret.append("{vid0_audio}: fully_copy - {vid0_audio} is reused 1:1 as the target video's complete final audio track.")
        types.append("audio reuse")
        wiring.insert(1, "audio of the source video -> ref_video_audio_0")
    return TaskResult(_ref_prompt(
        ctx, specs, types, defs,
        "The target video is an edited version of {vid0}, re-rendered as %s%s. Action, timing and camera are unchanged." % (look, style_of),
        ret,
        "The same shot as {vid0}, re-rendered as %s%s. Every subject keeps its position, motion and timing." % (look, style_of),
        "The original soundtrack of the source video." if ctx.source_has_audio else "Ambience matching the source scene."),
        "ref", wiring,
        ["Name technique, stroke, palette and texture, not only the style's name.", "Style LoRAs around 0.5 keep the reference readable."], specs)


def _previz(ctx):
    look, action = _s(ctx.target, "photorealistic footage at golden hour"), _s(ctx.detail, "the action of the structure video plays out in full")
    specs = [G.RefSpec("video", "structure")]
    defs = ["{vid0} is the structure video that defines layout, motion and timing."]
    ret = ["{vid0}: attribute_transfer - layout, geometry, motion and timing only; its grey untextured look is never shown."]
    wiring = ["clay / grey-box render (24 fps) -> ref_video_0"]
    with_look = ""
    if ctx.use_image:
        specs.append(G.RefSpec("image", "look"))
        defs.append("{img0} is the look reference for materials, lighting and colour.")
        ret.append("{img0}: weak_reference - only materials, lighting and colour are followed.")
        wiring.append("look plate (never a clay frame) -> ref_image_0")
        with_look = ", with the look of {img0}"
    return TaskResult(_ref_prompt(
        ctx, specs, ["reference generation"], defs,
        "The target video renders the action of {vid0} as %s: same layout, motion and camera%s." % (look, with_look),
        ret,
        "One continuous take rendered as %s. %s, following the layout, motion and camera of {vid0} frame by frame." % (look, _cap(action)),
        "Sounds of the action in the described space."), "ref", wiring,
        ["For frame-exact structure use the core node Apply MiniMax H3 Fun ControlNet (control_video) on the FL2VA model.",
         "The look comes from the look plate and the text, never from the grey render."], specs)


def _continuation(ctx):
    what = _s(ctx.target, "the action goes on naturally")
    specs = [G.RefSpec("video", "continuation source", has_audio=ctx.source_has_audio, audio_role="soundtrack", audio_retention="reference")]
    defs = ["{vid0} is the source video being continued."]
    ret = ["{vid0}: fully_preserved - the target video continues from its last moment with the same subjects, setting and light."]
    types, wiring = ["video continuation"], ["previous clip -> ref_video_0"]
    if ctx.source_has_audio:
        defs.append("{vid0_audio} is the original soundtrack of {vid0}.")
        ret.append("{vid0_audio}: reference - the new audio continues its voices, ambience and level without copying the signal.")
        types.append("audio reference")
        wiring.append("its audio -> ref_video_audio_0")
    return TaskResult(_ref_prompt(
        ctx, specs, types, defs, "The target video continues {vid0} from its last moment: %s." % what, ret,
        "Continue the same shot as one unbroken take. %s." % _cap(what), "The same location sound, continuing as one unbroken recording."),
        "ref", wiring,
        ["For seamless joins prefer NKD AV Latent Extend (the last frames are carried inside the latent).",
         "Open by describing the previous framing, then only what is new."], specs)


# ───────────────────────────────────────────────────────────── presets (masked latent)
def _head_swap(ctx):
    subject = _s(ctx.subject, "the man in the scene")
    specs = [G.RefSpec("image", "appearance", subject=1, subject_desc=subject)]
    return TaskResult(_ref_prompt(
        ctx, specs, ["reference generation"],
        ["<Subject 1> is %s, whose head, face and hair come from {img0}." % subject],
        "%s keeps the body, clothes, acting and surroundings of the shot; only the head, face and hair are those of {img0}." % _cap(subject),
        ["<Subject 1> (appears in [Shot 1]): partially_preserved - face, hair and head shape come from {img0}; expression, "
         "head motion and lighting follow the scene."],
        "The same shot and performance. <Subject 1> shows the face, hair and head shape of {img0}, lit by the light of the "
        "scene, with the neck blending naturally into the original body.",
        "The original sound of the shot."), "masked",
        ["face / head image -> ref_image_0 (ref_image_size: max)",
         "source video + tracked head mask -> NKD Mask Ops (vae + model) -> NKD AV Latent (audio: keep)",
         "use the NKD AV Latent output instead of the empty latent of Reference To Video"],
        ["The mask covers head, hair and neck with margin: H3 regenerates whole 32 px blocks.",
         "Small face in frame: NKD Face Crop, generate larger, NKD Face Stitch."], specs)


def _background_swap(ctx):
    subject, place = _s(ctx.subject, "the person in the scene"), _s(ctx.target, "a night market lit by warm lanterns")
    specs = [G.RefSpec("image", "environment")] if ctx.use_image else []
    defs = ["<Subject 1> is %s, kept exactly as in the source shot." % subject]
    ret = ["<Subject 1> (appears in [Shot 1]): fully_preserved - body, clothing, performance and position are untouched."]
    wiring = ["source video + inverted subject mask -> NKD Mask Ops (vae + model) -> NKD AV Latent"]
    from_pic = ""
    if ctx.use_image:
        defs.append("{img0} shows the new environment.")
        ret.append("{img0}: partially_preserved - location, palette and lighting are followed; its framing adapts to the shot.")
        wiring.insert(0, "new background image -> ref_image_0")
        from_pic = ", the environment of {img0}"
    return TaskResult(_ref_prompt(
        ctx, specs, ["reference generation"], defs,
        "<Subject 1> performs the same action, now in %s%s." % (place, from_pic), ret,
        "The same performance and framing. Behind and around <Subject 1> lies %s%s, with depth, parallax and light that match the camera." % (place, from_pic),
        "Ambience of the new location."), "masked", wiring,
        ["The subject is not repainted: if the new light does not match, add a gentle global pass afterwards.",
         "Set the audio to regenerate if the ambience must change too."], specs)


def _insert_object(ctx):
    thing, where = _s(ctx.target, "the object"), _s(ctx.detail, "placed naturally in the marked area")
    specs = [G.RefSpec("image", "object", subject=1, subject_desc=thing)] if ctx.use_image else []
    if ctx.use_image:
        defs = ["<Subject 1> is %s shown in {img0}." % thing]
        ret = ["<Subject 1> (appears in [Shot 1]): fully_preserved - shape, colour and surface details are retained."]
    else:
        defs = ["<Subject 1> is %s." % thing]
        ret = ["<Subject 1> (appears in [Shot 1]): fully_preserved - it keeps one consistent shape and colour through the shot."]
    wiring = ["source video + mask of the area (include shadow and reflections) -> NKD Mask Ops -> NKD AV Latent"]
    if ctx.use_image:
        wiring.insert(0, "image of the element -> ref_image_0")
    return TaskResult(_ref_prompt(
        ctx, specs, ["reference generation"], defs,
        "The scene stays as it is. <Subject 1> is added, %s, lit by the light of the scene." % where, ret,
        "The same shot. <Subject 1>, %s, is %s, casting a soft shadow and picking up the reflections of its surroundings. "
        "Everything else is unchanged." % (thing, where),
        "The original sound of the shot."), "masked", wiring,
        ["Describe the whole shot, not only the object: the model sees the context.", "If the element makes noise, set the audio to follow mask."], specs)


def _face_refine(ctx):
    """A small or soft face redrawn on its own: a square of context that follows the head smoothly, enlarged with Lanczos
    to the model's size, a partial denoise inside a context mask with the character's face as reference, and the
    paste back through the head mask with a soft edge."""
    subject = _s(ctx.subject, "the woman")
    action = _s(ctx.target, "looks ahead and turns her head to one side")
    detail = _cap(_s(ctx.detail, "natural skin texture with fine pores; eyelashes, eyebrows and single strands of hair are sharply defined"))
    wiring = ["source shot, on the frame grid -> a head mask per frame: a SAM3 video track of 'head' (the whole head with its hair), "
              "or NKD Face Mask (mask_region face, forehead 1.6) with a larger padding below",
              "shot + head mask -> H3 Stable Crop (size 1024, padding 1.5 around a head mask or 1.8 around a face mask, smooth 6, scale "
              "follow, lock off): crop, crop_mask, track. The crop is enlarged with Lanczos, never with an upscale model. Preview `window` "
              "over the shot to see the square travel",
              "crop_mask -> NKD Mask Ops (fill_holes, expand 64, feather 32; vae and model connected) -> latent_mask: the context mask",
              "crop + the shot's audio -> NKD AV Latent (audio_mode keep, latent_mask: the context mask) -> latent",
              "MiniMax H3 Reference To Video at the crop size (width = height = 1024), length = the shot's frame count",
              "sampler er_sde, a partial schedule (Pika Flex: 0.8, 0.571, 0.333, 0), a new seed, latent from NKD AV Latent",
              "Separate AV Latent -> VAE Decode -> H3 Stable Stitch (images: the shot, crop: the refined crop, track; expand 16, feather 48, "
              "time_smooth 2, border 24): the head returns through its mask, with a soft edge",
              "Create Video with the shot's own audio",
              "fast head moves (De-RoPE): one pass per span of H3 Motion Spans. NKD Temporal Crop (crop + audio, the span) -> latent and slowed "
              "frames; the crop_mask, blacked outside the span, through a second NKD Temporal Crop with the same span -> NKD Mask Ops -> "
              "NKD AV Latent Mask (audio_mode keep); sample; NKD Temporal Stitch returns the span to the crop before H3 Stable Stitch"]
    tips = ["Write the face as a close-up of its own: the model only sees the crop.",
            "The square is a context window, not a face lock: it follows the head's overall move and size smoothly (smooth = sigma in frames) "
            "and leaves the shot's small vibrations inside the crop. A window that jumps frame by frame turns them into motion the model "
            "reads as errors. Keep lock off unless the subject bounces hard.",
            "size is the side the model works on: 1024 gives it room for skin and hair. The gap between the head's size in the shot and "
            "that side is filled with Lanczos: the detail comes from the refine. An upscale model flattens the skin and the refine "
            "draws nothing fine on it.",
            "The denoise is the knob: high enough to redraw skin, eyes and hair, low enough to leave pose, light and surroundings "
            "alone. Start at 0.8; add 0.923 above for a badly formed face; start at 0.571 when only the skin needs work.",
            "Two masks from the same head mask, both soft and both grown outwards: the context mask (where the model may work) and the "
            "paste mask of H3 Stable Stitch (what returns to the shot). Never paste through a hard mask: the cut shows in the hair.",
            "The paste feather goes outwards: 48 hides the join in the surroundings; lower it (20) when it takes in too much of them.",
            "Change the seed from the one that generated the shot."]
    sound = "The original sound of the shot."
    if not ctx.use_image:
        say = _say(ctx, _cap(subject))
        body = ("An extreme close-up of %s. %s. %s %s.%s The camera stays locked on the face."
                % (subject, detail, _cap(subject), action, " " + say if say else ""))
        return TaskResult(_base_prompt(ctx, body, sound), "masked", wiring, tips)
    specs = [G.RefSpec("image", "appearance", subject=1, subject_desc=subject)]
    say = _say(ctx, "<Subject 1>")
    return TaskResult(_ref_prompt(
        ctx, specs, ["reference generation"],
        ["<Subject 1> is %s depicted in {img0}. Use the picture exclusively as a reference for identity, face and hair, "
         "not as the opening frame." % subject],
        "An extreme close-up of the head of <Subject 1>, who %s." % action,
        ["<Subject 1> (appears in [Shot 1]): fully_preserved - identity, facial structure, skin and hair are retained."],
        "An extreme close-up of <Subject 1>, %s. %s. <Subject 1> %s.%s The camera stays locked on the face."
        % (subject, detail, action, " " + say if say else ""),
        sound), "ref", wiring + ["character picture -> NKD Face Crop (size 1024, padding 2.2, mask_region none) -> ref_image_0 (ref_image_size: max)"],
        tips, specs)


def _zone_refine(ctx):
    """A zone of the shot redrawn on its own (a sign, a logo, a prop, a vehicle, a whole person): the route of the face
    refiner with the window in the zone's own shape. A tracked mask, a steady crop enlarged with Lanczos, a
    partial denoise inside a context mask (with a clean picture of the zone as reference when there is one) and the
    paste back through the zone's mask with a soft edge."""
    subject = _s(ctx.subject, "the front of the tram")
    action = _s(ctx.target, "comes closer along the street")
    detail = _cap(_s(ctx.detail, "edges, lettering and surface texture are sharply defined and stay the same from frame to frame"))
    wiring = ["source shot (the finished or the upscaled one), on the frame grid -> a mask of the zone per frame: a SAM3 video track of its "
              "name ('tram', 'sign', 'logo', 'person', 'car'), or any roto",
              "shot + zone mask -> H3 Stable Crop (aspect: from the mask, or the zone's shape; size 1024 to 1536 on the longest side; "
              "padding 1.3 to 1.6; smooth 6; scale follow): crop, crop_mask, track, width, height. The crop is enlarged with Lanczos, "
              "never with an upscale model",
              "crop_mask -> NKD Mask Ops (fill_holes, expand 48, feather 32; vae and model connected) -> latent_mask: the context mask",
              "crop + the shot's audio -> NKD AV Latent (audio_mode keep, latent_mask: the context mask) -> latent",
              "conditioning at the crop's width and height, length = the shot's frame count",
              "sampler er_sde, a partial schedule (Pika Flex: 0.8, 0.571, 0.333, 0), a new seed, latent from NKD AV Latent",
              "Separate AV Latent -> VAE Decode -> H3 Stable Stitch (images: the shot, crop: the refined crop, track; expand 16, feather 48, "
              "time_smooth 2, border 24): the zone returns through its mask, with a soft edge",
              "Create Video with the shot's own audio",
              "fast zones (De-RoPE): H3 Pass Spans gives the spans and the mask of each pass. NKD Temporal Crop (crop + audio, the span) -> "
              "latent and slowed frames; the pass mask through a second NKD Temporal Crop with the same span -> NKD Mask Ops -> NKD AV Latent "
              "Mask (audio_mode keep); sample; NKD Temporal Stitch returns the span to the crop before H3 Stable Stitch"]
    tips = ["Write the zone as a shot of its own: the model only sees the crop. Name what has to read clearly; write a sign's words in quotes.",
            "size is the scale control: 0 leaves the zone at its own pixel size (already large, it only needs redrawing); 1024 to 1536 makes "
            "the model work on it larger. The difference is filled with Lanczos, never with an upscale model: the refine draws the detail.",
            "The window takes the zone's shape (aspect): a standing person 9:16 or 2:3, a sign or a logo 16:9 or 3:2, 'from the mask' when in "
            "doubt. It travels and changes size smoothly, so a zone that comes towards the camera stays framed the same way.",
            "A zone that starts tiny has little to recover in those frames: give H3 Pass Spans only the stretch where it is large enough, "
            "or accept that the first frames gain less.",
            "The denoise is the knob: 0.8 redraws shapes that came out broken (letters, faces behind glass); 0.571 keeps the drawing and "
            "cleans it; add 0.923 above when the zone has to be re-made.",
            "Lettering and logos hold from frame to frame when the model has them as a reference: a clean picture of the sign or the logo "
            "(the artwork, or one frame of the crop corrected with H3-Image) in Reference To Video.",
            "Context mask and paste mask are both soft and grown outwards. Never paste through a hard mask: the cut shows.",
            "Change the seed from the one that generated the shot."]
    sound = "The original sound of the shot."
    if not ctx.use_image:
        body = "A close view of %s. %s. %s %s. The framing stays locked on it." % (subject, detail, _cap(subject), action)
        return TaskResult(_base_prompt(ctx, body, sound), "masked",
                          wiring[:4] + ["MiniMax H3 Image To Video (no frames connected: the text guides the redraw) at the crop's width and height, "
                                        "length = the shot's frame count"] + wiring[5:], tips)
    specs = [G.RefSpec("image", "appearance", subject=1, subject_desc=subject)]
    return TaskResult(_ref_prompt(
        ctx, specs, ["reference generation"],
        ["<Subject 1> is %s depicted in {img0}. Use the picture exclusively as a reference for its shapes, lettering, colours and "
         "materials, not as the opening frame." % subject],
        "A close view of <Subject 1>, which %s." % action,
        ["<Subject 1> (appears in [Shot 1]): fully_preserved - shapes, lettering, colours and materials are retained."],
        "A close view of <Subject 1>, %s. %s. <Subject 1> %s. The framing stays locked on it." % (subject, detail, action),
        sound), "ref",
        wiring[:4] + ["MiniMax H3 Reference To Video at the crop's width and height, length = the shot's frame count",
                      "clean picture of the zone (artwork, or a corrected frame of the crop) -> ref_image_0 (ref_image_size: max)"] + wiring[5:],
        tips, specs)


def _masked_base(body, sound, wiring, tips):
    def make(ctx):
        return TaskResult(_base_prompt(ctx, body(ctx), sound), "masked", wiring, tips)
    return make


def _dub_body(ctx):
    subject = _s(ctx.subject, "the presenter")
    text = G._one_line(ctx.dialogue) or "WRITE THE NEW LINE HERE."
    voice = G._one_line(ctx.voice).rstrip(".,")
    return ("The same shot and performance. %s (S1) now says%s: <d>[%s] %s</d> The mouth and jaw articulate the new words; "
            "eyes, head motion and the setting are unchanged." % (_cap(subject), " " + voice if voice else "", ctx.language, text))


def _modify_body(ctx):
    return ("The same shot and performance. %s now %s. Everything else is unchanged."
            % (_cap(_s(ctx.subject, "the man")), _s(ctx.target, "wears round gold-rimmed glasses that stay fixed on his nose as he moves")))


def _makeup_body(ctx):
    return ("A close shot of %s with unchanged framing and acting. %s. Eyes, mouth and expression are unchanged."
            % (_s(ctx.subject, "the woman's face"), _cap(_s(ctx.target, "Her skin is even and natural with visible pores; the dark circles under her eyes are gone"))))


def _remove_body(ctx):
    return "The same shot. %s." % _cap(_s(ctx.target, "The wall behind the subject is empty: plain plaster lit by soft daylight"))


def _outpaint_body(ctx):
    return "The same shot, reframed. %s." % _cap(_s(ctx.target, "Above the subject the trees continue into a pale sky; below, the path extends toward the camera"))


# ───────────────────────────────────────────────────────────── presets (base)
def _extend(ctx):
    what = _s(ctx.target, "the action goes on naturally")
    return TaskResult(_base_prompt(ctx, "Continue the same shot as one unbroken take. %s." % _cap(what), "The same location sound, continuing as one unbroken recording."),
                      "base", ["previous sampler latent + new empty latent -> NKD AV Latent Extend (overlap_chunks 2)",
                               "after decoding: KJ Image Batch Extend With Overlap + Trim Audio Duration"],
                      ["Describe only what is new; the overlap carries continuity.", "Do not end a spoken line inside the last 17 frames."], validated=True)


def _bridge(ctx):
    place = _s(ctx.detail, "shot")
    body = ("Generate only the missing interval between the protected end of the first excerpt and the protected beginning of "
            "the second excerpt from the same continuous %s. Make the shot fully continuous, avoid cuts, avoid fades." % place)
    return TaskResult(_base_prompt(ctx, body, "Continue the same location recording through the missing interval, matching level, "
                                              "spatial character and timing at both protected ends."),
                      "base", ["clip A end + clip B start -> NKD Timeline (gaps -> generate) -> NKD Mask Ops -> NKD AV Latent (follow mask)"],
                      ["Fill timeline gaps with 'hold last frame', never with black."], validated=True)


def _foley(ctx):
    body = _s(ctx.target, "Every action in the shot makes its own clear sound at the moment it happens")
    return TaskResult(_base_prompt(ctx, _cap(body) + ".", "A natural room tone under the described sounds."), "masked",
                      ["final video -> NKD AV Latent with a black latent_mask (picture kept) and audio: regenerate"],
                      ["Describe each sound inside the shot, at its moment.", "Audio mask 0.9-0.95 with follow mask gives a variation of the original."],
                      validated=True)


PRESETS = {
    "consistent character": _consistent_character,
    "character swap": _character_swap,
    "head / face swap (masked)": _head_swap,
    "background swap (masked)": _background_swap,
    "motion transfer": _motion_transfer,
    "performance reference": _performance,
    "camera transfer": _camera_transfer,
    "exact voice (audio reuse)": _exact_voice,
    "voice timbre (audio reference)": _voice_timbre,
    "restyle": _restyle,
    "previz render (clay video)": _previz,
    "continuation (reference)": _continuation,
    "insert object (masked)": _insert_object,
    "dub / lipsync (masked)": _masked_base(_dub_body, "Only the voice in the original room tone.",
                                           ["source video + tracked mouth/jaw mask -> NKD Mask Ops -> NKD AV Latent",
                                            "new voice recording as the latent's audio, mode keep"],
                                           ["Mask mouth, jaw and lower cheeks with a wide margin.", "Clean voice without music lip-syncs best."]),
    "modify detail (masked)": _masked_base(_modify_body, "The original sound of the shot.",
                                           ["source video + tracked mask of the area -> NKD Mask Ops (temporal_expand 2-4) -> NKD AV Latent (audio: keep)"],
                                           ["To remove something, describe what is seen in its place.", "Small area: NKD Inpaint Crop, generate larger, Stitch."]),
    "digital makeup (masked)": _masked_base(_makeup_body, "The original sound of the shot.",
                                            ["NKD Face Crop (mask_region: skin) -> masked H3 pass -> NKD Face Stitch",
                                             "optional: a hand-retouched frame as a guide at position 0 (NKD MiniMax Guides)"],
                                            ["Start from a low sigma (0.4-0.6) to retouch without redrawing the face."]),
    "face refine (crop, mask, reference)": _face_refine,
    "zone refine (crop, mask)": _zone_refine,
    "remove object (masked)": _masked_base(_remove_body, "The original sound of the shot.",
                                           ["source video + tracked mask with margin -> NKD Mask Ops (expand, fill_holes) -> NKD AV Latent (audio: keep)"],
                                           ["Never name what you remove; describe what is there instead.", "Cover the object's shadow and reflection too."]),
    "reframe / outpaint (masked)": _masked_base(_outpaint_body, "The original sound of the shot.",
                                                ["source video -> NKD Crop / Outpaint (mode Outpaint, divisible_by 32) -> its mask -> NKD Mask Ops -> NKD AV Latent"],
                                                ["Say what fills each new area: above, below, to the sides."]),
    "extend (latent overlap)": _extend,
    "bridge two clips": _bridge,
    "foley / audio only": _foley,
}
PRESET_NAMES = tuple(PRESETS)


def build_task(name: str, ctx: TaskContext) -> TaskResult:
    if name not in PRESETS:
        raise ValueError("unknown task preset %r" % (name,))
    return PRESETS[name](ctx)


# ───────────────────────────────────────────────────────────── LLM brief
_RULES_COMMON = """You write prompts for the MiniMax H3 video model. Output ONLY the final prompt, with no commentary.
Write in English. Keep any dialogue, lyrics and on-screen text in their original language.
Describe what is seen and heard, moment by moment; do not summarise a plot and do not use negations.
Speakers: give each a stable id (S1), (S2). Put the speaker's description, id, action and delivery OUTSIDE the tags and
only the language tag and the literal words inside: The baker with a calm voice (S1) says: <d>[English] Words here.</d>
Voiceover uses the exact phrase "says in an off-screen voiceover" and then states that the lips remain closed.
Visible text goes in English double quotes, verbatim.
Camera: one move at a time, as "The camera pushes in with small amplitude at slow speed". Moves: static, zoom in/out,
push in, pull out, pan, tilt, truck, pedestal, arc, tracking, roll, shake, POV.
Shots: [Shot 1] has no time. Later shots start "[Shot N] At MM:SS.mmm, the camera cuts to ..." with increasing times
inside the clip. Give each shot 2 to 4 distinct actions; avoid shots shorter than 1.2 seconds.
Sound that belongs to an action is written next to that action."""

_RULES_BASE = """FORMAT (three fields, one line each, in this order):
integrated_multimodal_description: [Shot 1] <style>, <composition, subjects, action, camera, sound> [Shot 2] At ...
overall_soundscape: <1 to 4 sentences of ambience and effects; never empty>
non_diegetic_music: <1 to 3 sentences, or N/A>
If an instruction line is supplied, copy it verbatim as the first line, followed by one blank line."""

_RULES_REF = """FORMAT (six sections, each name on its own line followed by its content, in this order):
subject_definitions: one line per <Subject N> saying who it is and which reference it comes from; one line per audio role.
summary: starts with the task type in brackets, e.g. [reference generation + audio reference], then 2-4 sentences.
  Task types: video editing, video continuation, keyframe completion, reference generation, audio reference, audio reuse.
  A video editing summary begins: The target video is an edited version of <Video N>.
retention_analysis: one line per subject or reference: <Subject 1> (appears in [Shot 1]): fully_preserved - what is kept.
  Visual markers: fully_preserved, partially_preserved, attribute_transfer, weak_reference.
  Audio markers: fully_copy, partially_copy, reference, weak_reference. No dialogue and no speaker ids here.
detailed_description: one or two style sentences, then each shot on its own line. 350-500 words for new footage.
  Restate each character's key look in every shot. When a subject speaks write: <Subject N> (S1) says ..., <d>[..] ..</d>
overall_soundscape: ambience and effects; name a reference audio here if it is heard.
non_diegetic_music: the score, or N/A.
Use ONLY the labels listed under AVAILABLE LABELS, exactly as written. A reference picture that is not a frame of the
video must be described as a reference, "not as the opening frame"."""


def llm_brief(fmt: str, request: str, label_map: str = "", duration_text: str = "", instruction: str = "", draft: str = ""):
    """(system_prompt, user_message) for an LLM that writes or expands the long description."""
    if fmt not in ("base", "ref"):
        raise ValueError("fmt must be 'base' or 'ref'")
    system = _RULES_COMMON + "\n\n" + (_RULES_REF if fmt == "ref" else _RULES_BASE)
    user = ["REQUEST:\n" + (request.strip() or "(describe the shot)")]
    if duration_text:
        user.append("CLIP DURATION: %s seconds. Every time you write must fall inside it." % duration_text)
    if fmt == "ref":
        user.append("AVAILABLE LABELS:\n" + (label_map.strip() or "(none)"))
    if instruction:
        user.append("INSTRUCTION LINE (copy verbatim as line 1):\n" + instruction)
    if draft.strip():
        user.append("DRAFT TO KEEP AND EXPAND (keep its labels, sections and dialogue exactly):\n" + draft.strip())
    return system, "\n\n".join(user)
