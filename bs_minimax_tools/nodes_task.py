# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""H3 Task Prompt and H3 Image Task Prompt: choose the task and fill in only what that task asks for.

The task menu changes the node: a character swap shows 'who is replaced' and 'the new character'; a restyle shows 'the new look'.
Menus that change a node's fields only exist in ComfyUI's node API, so this module needs ComfyUI to define the nodes; the table of
fields and the prompt building live in task_fields.py and need nothing.
"""
from __future__ import annotations

from . import h3i_styles as S
from . import nodes_image, nodes_prompt
from . import task_fields as F

try:  # a menu that changes the node's fields comes from ComfyUI's node API
    from comfy_api.latest import io
except Exception:  # pragma: no cover - outside ComfyUI (the pack's own tests)
    io = None

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

if io is not None and hasattr(io, "DynamicCombo"):

    def _input(table, task, field):
        # The id stays the field's own name, so saved workflows keep their values; the name shown adds the picture it describes.
        if field.kind == "toggle":
            return io.Boolean.Input(field.label, default=True, tooltip=field.tooltip)
        if field.kind == "language":
            return io.Combo.Input(field.label, options=list(F.G.LANGUAGES), default="English", tooltip=field.tooltip, advanced=field.advanced)
        return io.String.Input(field.label, display_name=F.field_display_name(table, task, field), default="", multiline=field.kind == "text",
                               placeholder=field.example or None, tooltip=F.field_tooltip(table, task, field) or None, advanced=field.advanced)

    def _menu(table, tasks, tooltip):
        # Per task, the references it takes (shown on the node as soon as the task is chosen) and its help (the '?' of the node).
        about = {task: {"refs": F.task_references(table, task), "help": F.task_help(table, task)} for task in tasks}
        return io.DynamicCombo.Input("task", tooltip=tooltip, extra_dict={"bs_tasks": about},
                                     options=[io.DynamicCombo.Option(task, [_input(table, task, f) for f in table[task]]) for task in tasks])

    class BSH3Task(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(
                node_id="BSH3Task",
                display_name="BS H3 Task Prompt",
                category=nodes_prompt.CATEGORY,
                description=("The finished prompt of a production task. Choose the task and the node shows only what that task asks for, under "
                             "its own name: who is replaced, the new place, the new line. A blank left empty writes the example shown in grey. "
                             "The result lists, step by step, which picture, video and sound goes into which socket."),
                search_aliases=["minimax", "prompt preset", "character swap", "head swap", "background swap", "face refine", "zone refine",
                                "dubbing", "lip sync", "restyle", "motion transfer", "voice", "remove object", "outpaint", "foley"],
                is_output_node=True,
                inputs=[
                    _menu(F.VIDEO, F.VIDEO_TASKS, "The production task. The fields below it change with the task."),
                    io.String.Input("style", default="", tooltip="The overall look, in a few words: 'Live-action, cinematic'. Empty = none."),
                    io.String.Input("sound", default="", placeholder="Empty = the ambience line of the task.",
                                    tooltip="Ambience and effects of the whole clip, 1 to 4 sentences. Empty = the ambience line of the task."),
                    io.String.Input("scene", display_name="your own shot description", default="", multiline=True,
                                    placeholder="Optional. Empty = the task writes the shot from the fields above.",
                                    tooltip="Optional: the whole shot in your own words. It takes the place of the shot text the task writes; the "
                                            "fixed sections stay. A spoken line filled in above is added at its end, unless this text has its own <d> line."),
                    io.Int.Input("length", default=124, min=5, max=3600, step=17, tooltip=nodes_prompt.LENGTH[1]["tooltip"]),
                    io.String.Input("music", default="N/A", advanced=True, tooltip="Score the characters do not hear, or N/A."),
                ],
                outputs=[io.String.Output(display_name="prompt"), io.String.Output(display_name="wiring"), io.String.Output(display_name="check")],
            )

        @classmethod
        def execute(cls, task, style="", sound="", scene="", length=124, music="N/A") -> io.NodeOutput:
            prompt, wiring, check = F.video_task_from_menu(task, length, scene, style, sound, music)
            return io.NodeOutput(prompt, wiring, check, ui={"text": [check, wiring, prompt]})

    class BSH3ImageTask(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(
                node_id="BSH3ImageTask",
                display_name="BS H3 Image Task Prompt",
                category=nodes_image.CAT_PROMPT,
                description=("The finished prompt of a still-image task: replace, add, remove, relight, restyle, outfit, character sheet, "
                             "storyboard, first and last frame for video and more. Choose the task and the node shows only what that task asks "
                             "for. A blank left empty writes the example shown in grey. The result lists which picture goes into which socket."),
                search_aliases=["minimax", "h3 image", "prompt preset", "replace", "relight", "restyle", "outfit", "character sheet", "storyboard",
                                "poster", "inpaint", "outpaint"],
                is_output_node=True,
                inputs=[_menu(F.IMAGE, F.IMAGE_TASKS, "The task. The fields below it change with the task."),
                        io.Combo.Input("style_preset", display_name="style preset", options=list(S.NAMES), default=S.NONE, tooltip=S.TOOLTIP),
                        io.String.Input("style_notes", display_name="style, in your words", default="", advanced=True,
                                        placeholder="Optional: with rain on the windows", tooltip=S.NOTES_TOOLTIP)],
                outputs=[io.String.Output(display_name="prompt", tooltip="The finished prompt for the model, with the enhancer off."),
                         io.String.Output(display_name="wiring"), io.String.Output(display_name="check"),
                         io.String.Output(display_name="short instruction",
                                          tooltip="The same task in one short sentence, for the prompt enhancer or an adapter trained on short instructions.")],
            )

        @classmethod
        def execute(cls, task, style_preset=S.NONE, style_notes="") -> io.NodeOutput:
            result = F.image_task_from_menu(task, style_preset, style_notes)
            wiring = result.wiring_text()
            check = nodes_image._check(result.brief, len(result.pictures), result.family)
            return io.NodeOutput(result.brief, wiring, check, result.instruction, ui={"text": [check, wiring, result.brief]})

    NODE_CLASS_MAPPINGS = {"BSH3Task": BSH3Task, "BSH3ImageTask": BSH3ImageTask}
    NODE_DISPLAY_NAME_MAPPINGS = {"BSH3Task": "BS H3 Task Prompt", "BSH3ImageTask": "BS H3 Image Task Prompt"}
