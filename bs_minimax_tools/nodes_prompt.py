# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""Prompt nodes: build MiniMax H3 prompts in the official grammar without typing the grammar."""
from __future__ import annotations

from . import h3_grammar as G
from . import h3_grid as grid
from . import h3_light as L
from . import h3_tasks as T
from .nodes_refs import REFS, specs_of

CATEGORY = "Bone-Studio/MiniMax H3/Prompt"
SHOTS = "BS_H3_SHOTS"
CUT_PHRASES = ("the camera cuts to", "the shot cuts to", "the shot transitions to", "the shot changes to",
               "the shot switches to", "(already in the description)")
LENGTH = ("INT", {"default": 124, "min": 5, "max": 3600, "step": 17,
                  "tooltip": "Clip length in frames (from BS H3 Plan). Gives the duration the prompt's times are checked against."})


_sentence = L._sentence
shots_from_text = L.shots_from_text
SHOTS_HELP = L.SHOTS_HELP


def _shots_or_description(shots, description):
    if shots:
        return list(shots)
    if not G._one_line(description):
        raise ValueError("write a description")
    return shots_from_text(description)


def _duration(length: int) -> float:
    return grid.align_frame_count(length) / grid.FPS


class BSH3DialogueLine:
    DEPRECATED = True          # kept so saved workflows load; spoken lines are written in quotes in H3 Prompt

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "speaker": ("STRING", {"default": "The young woman with a quiet, breathy voice", "multiline": False,
                                       "tooltip": "Who speaks: a short description with the voice, or a label such as <Subject 1>."}),
                "speaker_id": ("INT", {"default": 1, "min": 1, "max": 9, "tooltip": "Stable id of this speaker across the whole prompt: 1 = (S1)."}),
                "text": ("STRING", {"default": "", "multiline": True, "tooltip": "The exact words, in their own language. No tags: they are added for you."}),
                "language": (list(G.LANGUAGES), {"default": "English"}),
                "delivery": (["on screen", "off-screen voiceover"], {"default": "on screen",
                                                                     "tooltip": "Voiceover uses the official phrase and states that the lips stay closed."}),
                "action": ("STRING", {"default": "", "multiline": False, "tooltip": "Optional action before speaking: 'places a loaf on the counter'."}),
                "tone": ("STRING", {"default": "", "multiline": False, "tooltip": "Optional tone after 'says': 'in a low, steady voice'."}),
            },
            "optional": {"previous": ("STRING", {"forceInput": True, "tooltip": "Earlier lines of the same shot, to chain several."})},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("dialogue",)
    FUNCTION = "build"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Writes one spoken line the way MiniMax H3 expects it: speaker, id and tone outside the tags, only the "
                   "language tag and the literal words inside <d>...</d>. Connect it to the dialogue input of BS H3 Shot.")

    def build(self, speaker, speaker_id, text, language, delivery, action, tone, previous=None):
        line = G.dialogue_line(speaker, speaker_id, text, language, delivery != "on screen", action, tone)
        return ((G._one_line(previous) + " " + line).strip() if previous else line,)


class BSH3Shot:
    DEPRECATED = True          # kept so saved workflows load; several shots are lines of H3 Prompt

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "description": ("STRING", {"default": "", "multiline": True,
                                           "tooltip": "What is seen and heard in this shot, in order: framing, subject, 2 to 4 actions, sounds."}),
                "cut_time": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 120.0, "step": 0.1,
                                       "tooltip": "Second at which this shot starts. Ignored for the first shot of the chain."}),
                "cut_phrase": (list(CUT_PHRASES), {"default": "the camera cuts to",
                                                   "tooltip": "Words placed after the cut time. With the default, write the description as 'a close-up of ...'."}),
                "camera": (["none"] + list(G.CAMERA_MOVES), {"default": "none"}),
                "amplitude": (["normal", "small", "large"], {"default": "normal"}),
                "speed": (["normal", "slow", "fast"], {"default": "normal"}),
                "camera_target": ("STRING", {"default": "", "multiline": False, "tooltip": "Optional end of the camera sentence: 'toward the folded letter in her hands'."}),
            },
            "optional": {
                "shots": (SHOTS, {"tooltip": "Previous shots in the chain."}),
                "dialogue": ("STRING", {"forceInput": True, "tooltip": "Lines from BS H3 Dialogue Line, appended to this shot."}),
            },
        }

    RETURN_TYPES = (SHOTS, "STRING")
    RETURN_NAMES = ("shots", "preview")
    FUNCTION = "add"
    CATEGORY = CATEGORY
    DESCRIPTION = ("One shot of the video. Chain several for a multi-shot clip: numbering and the 'At MM:SS.mmm' cut times "
                   "are written for you. The camera move is phrased in the official form (move, amplitude, speed).")

    def add(self, description, cut_time, cut_phrase, camera, amplitude, speed, camera_target, shots=None, dialogue=None):
        parts = [_sentence(description)]
        if camera != "none":
            parts.append(G.camera_clause(camera, "" if amplitude == "normal" else amplitude, "" if speed == "normal" else speed, camera_target))
        if dialogue:
            parts.append(_sentence(dialogue))
        body = " ".join(p for p in parts if p)
        if not body:
            raise ValueError("BS H3 Shot: the description is empty")
        phrase = "" if cut_phrase.startswith("(") else cut_phrase
        out = list(shots or []) + [G.Shot(body, cut_time, phrase)]
        return (out, "\n".join(G._shot_text(i, s) for i, s in enumerate(out)))


class BSH3Prompt:
    """The light prompt node. Plain text in, the official layout out; with references connected it writes the six sections."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"default": "", "multiline": True,
                                      "placeholder": "What is seen and heard, in order. For example:\n\nA woman in a red coat walks along a wet street and stops at a "
                                                     "bookshop window. The camera pushes in at slow speed. She says: \"It is closed.\"\n3.5: a close-up of her hand on the glass",
                                      "tooltip": L.PROMPT_HELP + " With references connected, name them in the text: <Subject 1> is the person of picture_1."}),
                "sound": ("STRING", {"default": "", "multiline": True,
                                     "placeholder": "Optional. Ambience and effects: light rain, footsteps on wet cobblestones, distant traffic.",
                                     "tooltip": "Ambience and effects of the whole clip, 1 to 4 sentences. Empty = the natural sound of the scene. H3 always makes sound."}),
                "style": ("STRING", {"default": "Live-action, cinematic", "multiline": False,
                                     "tooltip": "The overall look, placed at the start of the first shot: 'Live-action, cinematic', 'Hand-drawn 2D animation'. Empty = none."}),
                "start_from": (list(L.START_FROM), {"default": "text only", "display_name": "start from",
                                                    "tooltip": "Which frames you give MiniMax H3 Image To Video: none, the first, the first and the last, or the last. "
                                                               "It sets the fixed first line of the prompt. Not used when references are connected."}),
                "length": LENGTH,
                "language": (list(G.LANGUAGES), {"default": "English", "display_name": "spoken language",
                                                 "tooltip": "The language tag for the spoken lines written in quotes. 'says in Spanish: \"...\"' in the text wins over it."}),
                "music": ("STRING", {"default": "N/A", "multiline": False, "tooltip": "Score the characters do not hear, or N/A."}),
                "summary": ("STRING", {"default": "", "multiline": True, "display_name": "summary (with references)",
                                       "placeholder": "Empty = the opening of the prompt.",
                                       "tooltip": "Only with references: 2 to 4 sentences on what happens and what each reference is for. Empty = the opening of the prompt."}),
                "extra_definitions": ("STRING", {"default": "", "multiline": True, "display_name": "extra subject lines (with references)",
                                                 "tooltip": "Only with references: extra lines for subject_definitions."}),
                "extra_retention": ("STRING", {"default": "", "multiline": True, "display_name": "extra retention lines (with references)",
                                               "tooltip": "Only with references: extra lines for retention_analysis."}),
            },
            "optional": {"refs": (REFS, {"tooltip": "From H3 MultiReference. Connected, the result is the six-section reference prompt (Ref2VA): "
                                                    "subject_definitions and retention_analysis are written from the references."})},
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("prompt", "check")
    FUNCTION = "build"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Write the shot in plain words and get the prompt MiniMax H3 expects. One text for what is seen and heard, one for the sound. "
                   "Several shots: start a line with the second of the cut. Spoken lines: in quotes after 'says'. Without references it gives the "
                   "three-field prompt for text, first frame, first and last frame or last frame; with H3 MultiReference connected, the six sections "
                   "of a reference prompt. A text that already is a finished prompt passes through unchanged, checked.")

    def build(self, prompt, sound, style, start_from, length, language="English", music="N/A", summary="", extra_definitions="", extra_retention="", refs=None):
        specs = L.auto_subjects(specs_of(refs)) if refs else None
        text, check, _ = L.light_prompt(prompt, sound, style, music, start_from, length, specs, language, summary, None, extra_definitions, extra_retention)
        return (text, check)


class BSH3BasePrompt:
    DEPRECATED = True          # kept so saved workflows load; H3 Prompt replaces it

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mode": (["t2va (text only)", "i2va (first frame)", "fl2va (first + last frame)", "l2va (last frame)"], {"default": "t2va (text only)",
                         "tooltip": "Which frames you anchor with MiniMax H3 Image To Video. It decides the fixed first line of the prompt."}),
                "length": LENGTH,
                "style": ("STRING", {"default": "Live-action, cinematic", "multiline": False, "tooltip": "Overall style, placed at the start of Shot 1."}),
                "description": ("STRING", {"default": "", "multiline": True, "tooltip": "What is seen and heard, in order. " + SHOTS_HELP}),
                "soundscape": ("STRING", {"default": "", "multiline": True, "tooltip": "Ambience and effects of the whole clip, 1 to 4 sentences. Never leave it empty: H3 does not do silence."}),
                "music": ("STRING", {"default": "N/A", "multiline": True, "tooltip": "Score the characters do not hear, or N/A."}),
            },
            "optional": {"shots": (SHOTS,)},
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("prompt", "check")
    FUNCTION = "build"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Builds the base MiniMax H3 prompt (T2VA, I2VA, FL2VA, L2VA): the exact instruction line for the mode "
                   "with the real duration to two decimals, then integrated_multimodal_description, overall_soundscape and "
                   "non_diegetic_music. Feed it to MiniMax H3 Image To Video or a CLIP Text Encode.")

    def build(self, mode, length, style, description, soundscape, music, shots=None):
        key = mode.split(" ")[0]
        frames = grid.align_frame_count(length)
        items = _shots_or_description(shots, description)
        prompt = G.build_base_prompt(key, items, soundscape, music, style, grid.duration_text(frames))
        lint = G.lint_prompt(prompt, frames / grid.FPS)
        lint.warnings += G.check_shot_times(items, frames / grid.FPS)
        return (prompt, lint.text())


class BSH3ReferencePrompt:
    DEPRECATED = True          # kept so saved workflows load; H3 Prompt writes the six sections when references are connected

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "refs": (REFS,),
                "length": LENGTH,
                "summary": ("STRING", {"default": "", "multiline": True,
                                       "tooltip": "2 to 4 sentences: what happens and what each reference is used for. The [task type] prefix is added for you."}),
                "style": ("STRING", {"default": "", "multiline": False, "tooltip": "Optional style sentence that opens detailed_description."}),
                "description": ("STRING", {"default": "", "multiline": True,
                                           "tooltip": "What is seen and heard, using <Subject N> and the labels of the label map. " + SHOTS_HELP}),
                "soundscape": ("STRING", {"default": "", "multiline": True}),
                "music": ("STRING", {"default": "N/A", "multiline": True}),
                "task_types": ("STRING", {"default": "auto", "multiline": False,
                                          "tooltip": "'auto' derives them from the roles. Or write them: video editing + reference generation + audio reuse."}),
            },
            "optional": {
                "shots": (SHOTS,),
                "extra_definitions": ("STRING", {"default": "", "multiline": True, "tooltip": "Extra lines for subject_definitions."}),
                "extra_retention": ("STRING", {"default": "", "multiline": True, "tooltip": "Extra lines for retention_analysis."}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("prompt", "label_map", "check")
    FUNCTION = "build"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Builds the six-section Ref2VA prompt from the declared references: subject_definitions, the summary with "
                   "its task-type prefix, a retention_analysis line per reference with the right marker, "
                   "detailed_description, overall_soundscape and non_diegetic_music. You write the summary and the shots.")

    def build(self, refs, length, summary, style, description, soundscape, music, task_types, shots=None, extra_definitions="", extra_retention=""):
        specs = specs_of(refs)
        items = _shots_or_description(shots, description)
        types = None
        if G._one_line(task_types).lower() not in ("", "auto"):
            types = [t.strip().strip("[]").strip() for t in task_types.split("+") if t.strip()]
            bad = [t for t in types if t not in G.TASK_TYPES]
            if bad:
                raise ValueError("BS H3 Reference Prompt: unknown task type(s) %s. Use: %s." % (", ".join(bad), ", ".join(G.TASK_TYPES)))
        prompt = G.build_reference_prompt(specs, summary, items, soundscape, music, style, types, extra_definitions, extra_retention)
        frames = grid.align_frame_count(length)
        pictures, videos, audios = G.label_counts(specs)
        lint = G.lint_prompt(prompt, frames / grid.FPS, pictures, videos, audios)
        lint.warnings += G.check_shot_times(items, frames / grid.FPS)
        if not G._one_line(summary):
            lint.warnings.append("the summary is empty: say in 2 to 4 sentences what happens and what each reference does")
        return (prompt, G.label_map_text(specs), lint.text())


class BSH3TaskPrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "task": (list(T.PRESET_NAMES), {"default": "character swap",
                                                "tooltip": "The production task. The 'wiring' output tells you which media goes where and which route it uses."}),
                "length": LENGTH,
                "subject": ("STRING", {"default": "", "multiline": False,
                                       "tooltip": "Who or what the task acts on: 'the man in the grey coat', 'the presenter'. Empty = a neutral placeholder."}),
                "target": ("STRING", {"default": "", "multiline": True,
                                      "tooltip": "What it becomes, what is added, the new look or place, or the action. Depends on the task; leave empty to see the example."}),
                "detail": ("STRING", {"default": "", "multiline": False, "tooltip": "Placement or setting: 'on the table to her left', 'in an empty warehouse'."}),
                "scene": ("STRING", {"default": "", "multiline": True, "tooltip": "Optional: your own full shot description. Replaces the preset's shot text; the fixed sections stay. "
                                                                               "A filled-in dialogue is added at its end, unless the scene already has its own <d> line."}),
                "dialogue": ("STRING", {"default": "", "multiline": True, "tooltip": "Words spoken, for the tasks that speak."}),
                "language": (list(G.LANGUAGES), {"default": "English"}),
                "voice": ("STRING", {"default": "", "multiline": False, "tooltip": "Optional tone: 'in a low, steady voice'."}),
                "style": ("STRING", {"default": "", "multiline": False}),
                "soundscape": ("STRING", {"default": "", "multiline": True, "tooltip": "Empty = the preset's default ambience line."}),
                "music": ("STRING", {"default": "N/A", "multiline": False}),
                "source_has_audio": ("BOOLEAN", {"default": True, "tooltip": "The source video comes with its soundtrack wired (ref_video_audio)."}),
                "use_image": ("BOOLEAN", {"default": True, "tooltip": "For tasks where the picture is optional (style, look, background, object): include it."}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("prompt", "wiring", "check")
    FUNCTION = "build"
    CATEGORY = CATEGORY
    DESCRIPTION = ("A finished prompt for a production task in one node: character swap, head swap, background swap, motion "
                   "transfer, exact voice, voice timbre, restyle, previz render, insert or remove an object, digital "
                   "makeup, dubbing, extension, bridge, foley. Labels are numbered for the wiring the task uses, which "
                   "the 'wiring' output lists step by step.")

    def build(self, task, length, subject, target, detail, scene, dialogue, language, voice, style, soundscape, music, source_has_audio, use_image):
        frames = grid.align_frame_count(length)
        ctx = T.TaskContext(subject=subject, target=target, detail=detail, scene=scene, dialogue=dialogue, language=language,
                            voice=voice, style=style, soundscape=soundscape, music=music, seconds=frames / grid.FPS,
                            source_has_audio=source_has_audio, use_image=use_image)
        result = T.build_task(task, ctx)
        pictures, videos, audios = G.label_counts(result.specs)
        lint = G.lint_prompt(result.prompt, frames / grid.FPS, pictures, videos, audios)
        return (result.prompt, result.wiring_text(), lint.text())


class BSH3PromptLint:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "length": ("INT", {"default": 0, "min": 0, "max": 3600, "tooltip": "Clip length in frames, to check times. 0 = unknown."}),
                "pictures": ("INT", {"default": -1, "min": -1, "max": 9, "tooltip": "How many <Picture> labels are wired. -1 = unknown. Ignored when refs are connected."}),
                "videos": ("INT", {"default": -1, "min": -1, "max": 3}),
                "audios": ("INT", {"default": -1, "min": -1, "max": 6}),
                "strict": ("BOOLEAN", {"default": False, "tooltip": "Stop the workflow when there are errors."}),
                # Last on purpose: a workflow saved when the prompt was a socket only keeps its other values in place.
                "prompt": ("STRING", {"default": "", "multiline": True, "placeholder": "A finished prompt to check. Type it here or connect a text.",
                                      "tooltip": "Type a finished prompt here or connect a text. It comes out unchanged, checked."}),
            },
            "optional": {"refs": (REFS, {"tooltip": "Counts the labels from the declared references."})},
        }

    RETURN_TYPES = ("STRING", "STRING", "BOOLEAN")
    RETURN_NAMES = ("prompt", "check", "ok")
    FUNCTION = "check"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Checks any MiniMax H3 prompt, hand-written or generated: sections present and in order, labels that "
                   "exist in the wiring, subjects defined, dialogue tags closed and tagged with a language, shot numbers "
                   "and cut times inside the clip, retention markers, negations, empty soundscape.")

    def check(self, prompt, length, pictures, videos, audios, strict, refs=None):
        if refs is not None:
            pictures, videos, audios = G.label_counts(specs_of(refs))
        lint = G.lint_prompt(prompt, _duration(length) if length > 0 else None,
                             None if pictures < 0 else pictures, None if videos < 0 else videos, None if audios < 0 else audios)
        if strict and not lint.ok:
            raise ValueError("BS H3 Prompt Lint:\n" + lint.text())
        return (prompt, lint.text(), lint.ok)


class BSH3LLMBrief:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "format": (["ref (six sections)", "t2va", "i2va", "fl2va", "l2va"], {"default": "ref (six sections)"}),
                "request": ("STRING", {"default": "", "multiline": True, "placeholder": "What you want, in any language and in your own words.",
                                       "tooltip": "What you want, in any language and in your own words."}),
                "length": LENGTH,
                "shots": ("INT", {"default": 1, "min": 1, "max": 12, "tooltip": "Planned number of shots (sets the shot index of the FL2VA / L2VA instruction line)."}),
            },
            "optional": {
                "label_map": ("STRING", {"forceInput": True, "tooltip": "From H3 MultiReference: the labels the LLM may use."}),
                "draft": ("STRING", {"forceInput": True, "tooltip": "A prompt to keep and expand, e.g. from H3 Prompt or H3 Task Prompt."}),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("system_prompt", "user_message")
    FUNCTION = "build"
    CATEGORY = CATEGORY
    DESCRIPTION = ("Prepares the instructions for any LLM node (local or API) to write or expand a MiniMax H3 prompt in the "
                   "official grammar: the rules, the clip duration, the labels it may use and the exact first line. Run "
                   "the LLM's answer through BS H3 Prompt Lint before encoding.")

    def build(self, format, request, length, shots, label_map="", draft=""):
        frames = grid.align_frame_count(length)
        text = grid.duration_text(frames)
        if format.startswith("ref"):
            return T.llm_brief("ref", request, label_map or "", text, "", draft or "")
        return T.llm_brief("base", request, "", text, G.instruction_line(format, text, shots), draft or "")


NODE_CLASS_MAPPINGS = {
    "BSH3Prompt": BSH3Prompt,
    "BSH3Shot": BSH3Shot,
    "BSH3DialogueLine": BSH3DialogueLine,
    "BSH3BasePrompt": BSH3BasePrompt,
    "BSH3ReferencePrompt": BSH3ReferencePrompt,
    "BSH3TaskPrompt": BSH3TaskPrompt,
    "BSH3PromptLint": BSH3PromptLint,
    "BSH3LLMBrief": BSH3LLMBrief,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "BSH3Prompt": "BS H3 Prompt",
    "BSH3Shot": "BS H3 Shot (older)",
    "BSH3DialogueLine": "BS H3 Dialogue Line (older)",
    "BSH3BasePrompt": "BS H3 Base Prompt (older)",
    "BSH3ReferencePrompt": "BS H3 Reference Prompt (older)",
    "BSH3TaskPrompt": "BS H3 Task Prompt",
    "BSH3PromptLint": "BS H3 Prompt Lint",
    "BSH3LLMBrief": "BS H3 LLM Brief",
}
