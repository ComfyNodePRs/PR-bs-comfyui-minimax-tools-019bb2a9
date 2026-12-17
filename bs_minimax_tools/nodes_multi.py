# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Enob-Studio S.L. and Juan Gea
"""H3 MultiReference and H3 Image MultiReference: every reference of a shot or a picture on one node.

The sockets grow as you connect them, the way ComfyUI's own MiniMax H3 nodes do, and they are numbered like the labels of the prompt:
picture_1 is <Picture 1>. They are written with ComfyUI's node API (growing inputs only exist there), so this module needs ComfyUI to
define them; the logic lives in multiref.py and needs nothing.
"""
from __future__ import annotations

from . import multiref as M
from . import nodes_image, nodes_refs

try:  # growing inputs come from ComfyUI's node API
    from comfy_api.latest import io
except Exception:  # pragma: no cover - outside ComfyUI (the pack's own tests)
    io = None

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}

if io is not None:
    Refs = io.Custom(nodes_refs.REFS)
    ImageRefs = io.Custom(nodes_image.REFS)

    def _grow(name, socket_type, names, tooltip):
        return io.Autogrow.Input(name, optional=True, template=io.Autogrow.TemplateNames(
            input=socket_type.Input(name.rstrip("s"), tooltip=tooltip), names=list(names), min=0))

    class BSH3MultiReference(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(
                node_id="BSH3MultiReference",
                display_name="BS H3 MultiReference",
                category=nodes_refs.CATEGORY,
                description=("Every reference of a Ref2VA shot on one node: up to 9 pictures, 3 videos (each with its soundtrack) and 3 audios. "
                             "Connect them and you are done: picture_1 is <Picture 1> in the prompt, video_1 is <Video 1>. "
                             "The optional text says what each one is, one line per reference, and the result lists every label."),
                search_aliases=["minimax", "ref2va", "reference image", "reference video", "reference audio", "subject", "multi reference",
                                "references"],
                inputs=[
                    io.String.Input("describe", multiline=True, default="", optional=True,
                                    placeholder="Optional, one line per reference:\npicture 1: a woman with short silver hair\n"
                                                "picture 2: environment\naudio 1: voice of Subject 1",
                                    tooltip="Optional. One line per reference, starting with its socket. Examples:\n"
                                            "picture 1: a woman in her forties with short silver hair\n"
                                            "picture 2: environment\n"
                                            "video 1: motion of Subject 1\n"
                                            "audio 1: voice of Subject 1\n"
                                            "Roles for pictures: appearance, first frame, last frame, keyframe, environment, object, style, look. "
                                            "Videos: source video, motion, performance, camera, structure, continuation source, appearance. "
                                            "Audios: voice timbre, exact speech, soundtrack, music, sound effects. "
                                            "With nothing written: pictures are appearance, videos are the source video, audios are a voice timbre."),
                    io.Combo.Input("video_soundtrack", options=list(M.SOUNDTRACK_USES), default=M.SOUNDTRACK_USES[0], optional=True, advanced=True,
                                   tooltip="Only for a video with its sound connected: reuse that sound as the final track, use it as a loose "
                                           "reference, or leave it out."),
                    _grow("pictures", io.Image, M.PICTURES, "A reference picture. picture_1 is <Picture 1> in the prompt."),
                    _grow("videos", io.Image, M.VIDEOS, "A reference video as frames at 24 fps (use H3 Conform Video first). video_1 is <Video 1>."),
                    _grow("video_sounds", io.Audio, M.VIDEO_SOUNDS, "The soundtrack of the video with the same number."),
                    _grow("audios", io.Audio, M.AUDIOS, "A sound on its own: a voice, music, effects. The result shows which <Audio> label it gets."),
                ],
                outputs=[Refs.Output(display_name="refs"), io.String.Output(display_name="label_map")],
            )

        @classmethod
        def execute(cls, describe="", video_soundtrack=M.SOUNDTRACK_USES[0], pictures=None, videos=None, video_sounds=None, audios=None) -> io.NodeOutput:
            entries, sockets, notes = M.video_entries(pictures, videos, video_sounds, audios, describe, video_soundtrack)
            label_map = M.video_label_map(entries, sockets, notes)
            return io.NodeOutput(entries, label_map, ui={"text": [label_map]})

    class BSH3ImageMultiReference(io.ComfyNode):
        @classmethod
        def define_schema(cls):
            return io.Schema(
                node_id="BSH3ImageMultiReference",
                display_name="BS H3 Image MultiReference",
                category=nodes_image.CAT_REFS,
                description=("Every reference picture of an H3-Image edit on one node. Connect them and you are done: picture_1 is <Picture 1>, "
                             "the picture being edited; picture_2 is <Picture 2>. The optional text says what each one brings, one line per "
                             "picture, and the result lists every label."),
                search_aliases=["minimax", "h3 image", "reference image", "picture", "subject", "edit", "multi reference", "references"],
                inputs=[
                    io.String.Input("describe", multiline=True, default="", optional=True,
                                    placeholder="Optional, one line per picture:\npicture 1: the woman\npicture 2: garment, the camel wool coat",
                                    tooltip="Optional. One line per picture. Examples:\n"
                                            "picture 1: the woman\n"
                                            "picture 2: garment, the camel wool coat\n"
                                            "picture 3: lighting | to: the whole scene\n"
                                            "Roles: edit base, character, object, garment, environment, text / logo, style, palette, lighting, pose, "
                                            "layout, material. Add 'light' to send a picture at its smallest size. After '|' you can add "
                                            "'keeps: ...', 'changes: ...' and 'to: ...'. With nothing written, picture_1 is the picture being edited."),
                    _grow("pictures", io.Image, M.IMAGE_PICTURES, "A reference picture. picture_1 is <Picture 1>, the picture being edited."),
                ],
                outputs=[ImageRefs.Output(display_name="refs"), io.String.Output(display_name="label_map")],
            )

        @classmethod
        def execute(cls, describe="", pictures=None) -> io.NodeOutput:
            entries, sockets, notes = M.image_entries(pictures, describe)
            label_map = M.image_label_map(entries, sockets, notes)
            return io.NodeOutput(entries, label_map, ui={"text": [label_map]})

    NODE_CLASS_MAPPINGS = {"BSH3MultiReference": BSH3MultiReference, "BSH3ImageMultiReference": BSH3ImageMultiReference}
    NODE_DISPLAY_NAME_MAPPINGS = {"BSH3MultiReference": "BS H3 MultiReference",
                                  "BSH3ImageMultiReference": "BS H3 Image MultiReference"}
